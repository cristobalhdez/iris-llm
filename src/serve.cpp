// iris-serve: minimal OpenAI-compatible HTTP server on 127.0.0.1:18081.
// Reuses the Phase6-A prefix-KV core (Model::prefix_reuse_plan/prefix_commit).
// Zero external HTTP deps: plain POSIX sockets + the repo JSON/tokenizer/model code.
#include "vk.hpp"
#include "model.hpp"
#include "itok.hpp"
#include "sampler.hpp"
#include "json_grammar.hpp"
#include "dflash_adaptive.hpp"
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace iris;

namespace {

volatile sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }

constexpr size_t MAX_HEADER_BYTES = 16 * 1024;
constexpr size_t MAX_BODY_BYTES = 4 * 1024 * 1024;
constexpr int DEFAULT_PORT = 18081;
constexpr int DEFAULT_MAX_SEQ = 8192;
constexpr int CLIENT_TIMEOUT_S = 30;

long long now_epoch() {
    auto t = std::chrono::system_clock::now();
    return (long long)std::chrono::duration_cast<std::chrono::seconds>(t.time_since_epoch()).count();
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    const size_t n = s.size();
    for (size_t i = 0; i < n; ) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"': out += "\\\""; ++i; break;
            case '\\': out += "\\\\"; ++i; break;
            case '\b': out += "\\b"; ++i; break;
            case '\f': out += "\\f"; ++i; break;
            case '\n': out += "\\n"; ++i; break;
            case '\r': out += "\\r"; ++i; break;
            case '\t': out += "\\t"; ++i; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                    ++i;
                } else if (c < 0x80) {
                    out.push_back((char)c);
                    ++i;
                } else {
                    // Validate UTF-8 sequence; emit \ufffd for malformed bytes/overlongs/surrogates.
                    size_t len = 0;
                    uint32_t cp = 0;
                    bool ok = false;
                    if (c >= 0xC2 && c <= 0xDF && i + 1 < n) {
                        unsigned char c1 = (unsigned char)s[i + 1];
                        if ((c1 & 0xC0) == 0x80) { len = 2; ok = true; }
                    } else if (c >= 0xE0 && c <= 0xEF && i + 2 < n) {
                        unsigned char c1 = (unsigned char)s[i + 1];
                        unsigned char c2 = (unsigned char)s[i + 2];
                        if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80) {
                            cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(c1 & 0x3F) << 6) | (uint32_t)(c2 & 0x3F);
                            if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) { len = 3; ok = true; }
                        }
                    } else if (c >= 0xF0 && c <= 0xF4 && i + 3 < n) {
                        unsigned char c1 = (unsigned char)s[i + 1];
                        unsigned char c2 = (unsigned char)s[i + 2];
                        unsigned char c3 = (unsigned char)s[i + 3];
                        if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80) {
                            cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(c1 & 0x3F) << 12) |
                                 ((uint32_t)(c2 & 0x3F) << 6) | (uint32_t)(c3 & 0x3F);
                            if (cp >= 0x10000 && cp <= 0x10FFFF) { len = 4; ok = true; }
                        }
                    }
                    if (ok) {
                        out.append(s.data() + i, len);
                        i += len;
                    } else {
                        out += "\\ufffd";
                        ++i;
                    }
                }
        }
    }
    return out;
}

std::string jnum(double v) {
    if (!std::isfinite(v)) v = 0.0;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6f", v);
    return buf;
}

// Compact JSON serializer (JSON object string for tool arguments and request
// object-typed arguments). Strings escaped with the strict JSON escaper.
std::string json_serialize(const Json& v) {
    switch (v.type) {
        case Json::Type::Null: return "null";
        case Json::Type::Bool: return v.b ? "true" : "false";
        case Json::Type::Number: {
            double d = v.as_double();
            if (!std::isfinite(d)) return "null";
            if (std::floor(d) == d && std::fabs(d) <= 9.0e15)
                return std::to_string((long long)d);
            char buf[64];
            auto r = std::to_chars(buf, buf + sizeof(buf), d);
            if (r.ec == std::errc()) return std::string(buf, (size_t)(r.ptr - buf));
            std::snprintf(buf, sizeof(buf), "%.17g", d);
            return buf;
        }
        case Json::Type::String: return "\"" + json_escape(v.str) + "\"";
        case Json::Type::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += ",";
                out += json_serialize(v.arr[i]);
            }
            out += "]";
            return out;
        }
        case Json::Type::Object: {
            std::string out = "{";
            for (size_t i = 0; i < v.obj.size(); ++i) {
                if (i) out += ",";
                out += "\"" + json_escape(v.obj[i].first) + "\":" + json_serialize(v.obj[i].second);
            }
            out += "}";
            return out;
        }
    }
    return "null";
}

// Parse a string field that must contain a JSON object; returns compact JSON.
static std::string sanitize_control_markers(std::string s) {
    static const char* kMarkers[] = {
        "<|turn>", "<turn|>", "<|channel>", "<channel|>",
        "<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>",
        "<|tool_response>", "<tool_response|>", "<|\"|>", "<|think|>",
        "<bos>", "<eos>", "<pad>", "<unk>", "<mask>",
        "<|image>", "<image|>", "<|image|>", "<|audio>", "<audio|>", "<|audio|>", "<|video|>",
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        "</s>", "<end_of_turn>", "<end_of_text>", "<|end|>"
    };
    for (const char* m : kMarkers) {
        std::string pat(m);
        size_t pos = 0;
        while ((pos = s.find(pat, pos)) != std::string::npos) {
            s.replace(pos, pat.size(), "[marker]");
            pos += 8;
        }
    }
    return s;
}

static void sanitize_schema_strings(Json& node) {
    if (node.is_string()) {
        node.str = sanitize_control_markers(std::move(node.str));
    } else if (node.is_array()) {
        for (auto& el : node.arr) sanitize_schema_strings(el);
    } else if (node.is_object()) {
        for (auto& kv : node.obj) {
            kv.first = sanitize_control_markers(std::move(kv.first));
            sanitize_schema_strings(kv.second);
        }
    }
}

static bool json_matches_type(const Json& v, const std::string& t, bool& known) {
    known = true;
    if (t == "object") return v.is_object();
    if (t == "array") return v.is_array();
    if (t == "string") return v.is_string();
    if (t == "boolean") return v.is_bool();
    if (t == "null") return v.is_null();
    if (t == "number") return v.is_number() && std::isfinite(v.as_double());
    if (t == "integer") {
        if (!v.is_number()) return false;
        double d = v.as_double();
        return std::isfinite(d) && std::floor(d) == d;
    }
    known = false;
    return false;
}

static bool json_value_equal(const Json& a, const Json& b, int& steps_left) {
    if (--steps_left < 0) return false;
    if (a.type != b.type) return false;
    switch (a.type) {
        case Json::Type::Null: return true;
        case Json::Type::Bool: return a.b == b.b;
        case Json::Type::Number:
            return std::isfinite(a.as_double()) && std::isfinite(b.as_double()) &&
                   a.as_double() == b.as_double();
        case Json::Type::String: return a.str == b.str;
        case Json::Type::Array:
            if (a.arr.size() != b.arr.size()) return false;
            for (size_t i = 0; i < a.arr.size(); ++i)
                if (!json_value_equal(a.arr[i], b.arr[i], steps_left)) return false;
            return true;
        case Json::Type::Object:
            if (a.obj.size() != b.obj.size()) return false;
            for (const auto& kv : a.obj) {
                const Json* bv = b.find(kv.first);
                if (!bv || !json_value_equal(kv.second, *bv, steps_left)) return false;
            }
            return true;
    }
    return false;
}

static bool validate_schema_supported(const Json& schema, std::string& err, int depth = 0) {
    if (depth >= 64) { err = "schema nesting depth exceeds 64"; return false; }
    if (schema.is_bool()) return true;
    if (!schema.is_object()) { err = "schema node must be an object or boolean"; return false; }
    static const std::unordered_set<std::string> kAllowed = {
        "type", "enum", "properties", "required", "additionalProperties", "items", "anyOf", "oneOf",
        "$schema", "$id", "title", "description", "default", "examples", "$comment",
        "deprecated", "readOnly", "writeOnly"
    };
    for (const auto& kv : schema.obj) {
        if (kAllowed.find(kv.first) == kAllowed.end()) {
            err = "unsupported JSON Schema keyword: " + kv.first;
            return false;
        }
    }
    if (const Json* tp = schema.find("type")) {
        auto check_t = [&](const std::string& t) {
            return t == "object" || t == "array" || t == "string" || t == "boolean" ||
                   t == "null" || t == "number" || t == "integer";
        };
        if (tp->is_string()) {
            if (!check_t(tp->as_string())) { err = "unknown schema type: " + tp->as_string(); return false; }
        } else if (tp->is_array() && !tp->arr.empty()) {
            for (const auto& el : tp->arr) {
                if (!el.is_string() || !check_t(el.as_string())) { err = "invalid entry in schema type array"; return false; }
            }
        } else {
            err = "schema type must be a string or non-empty array of strings";
            return false;
        }
    }
    if (const Json* en = schema.find("enum")) {
        if (!en->is_array()) { err = "schema enum must be an array"; return false; }
    }
    if (const Json* req = schema.find("required")) {
        if (!req->is_array()) { err = "schema required must be an array of strings"; return false; }
        std::unordered_set<std::string> seen;
        for (const auto& el : req->arr) {
            if (!el.is_string()) { err = "schema required entries must be strings"; return false; }
            if (!seen.insert(el.as_string()).second) { err = "schema required contains duplicate entry"; return false; }
        }
    }
    for (const char* kw : {"anyOf", "oneOf"}) {
        if (const Json* arr = schema.find(kw)) {
            if (!arr->is_array() || arr->arr.empty()) { err = std::string("schema ") + kw + " must be a non-empty array"; return false; }
            for (const auto& sub : arr->arr)
                if (!validate_schema_supported(sub, err, depth + 1)) return false;
        }
    }
    if (const Json* props = schema.find("properties")) {
        if (!props->is_object()) { err = "schema properties must be an object"; return false; }
        for (const auto& kv : props->obj)
            if (!validate_schema_supported(kv.second, err, depth + 1)) return false;
    }
    if (const Json* addl = schema.find("additionalProperties")) {
        if (!addl->is_bool() && !addl->is_object()) { err = "additionalProperties must be a boolean or object"; return false; }
        if (addl->is_object() && !validate_schema_supported(*addl, err, depth + 1)) return false;
    }
    if (const Json* items = schema.find("items")) {
        if (!items->is_bool() && !items->is_object()) { err = "items must be a boolean or object"; return false; }
        if (items->is_object() && !validate_schema_supported(*items, err, depth + 1)) return false;
    }
    return true;
}

static bool validate_json_schema_impl(const Json& v, const Json& schema, std::string& err,
                                      int& steps_left, const std::string& path, int depth) {
    if (--steps_left < 0) { err = path + ": schema validation step budget exceeded"; return false; }
    if (depth >= 64) { err = path + ": schema validation depth exceeded"; return false; }
    if (schema.is_bool()) {
        if (!schema.as_bool()) { err = path + ": disallowed by boolean false schema"; return false; }
        return true;
    }
    if (!schema.is_object()) { err = path + ": invalid non-object schema"; return false; }

    if (const Json* anyof = schema.find("anyOf")) {
        if (!anyof->is_array() || anyof->arr.empty()) { err = path + ": invalid anyOf"; return false; }
        std::string suberr;
        bool ok = false;
        for (const auto& sub : anyof->arr) {
            if (validate_json_schema_impl(v, sub, suberr, steps_left, path, depth + 1)) { ok = true; break; }
            if (steps_left < 0) { err = suberr; return false; }
        }
        if (!ok) { err = path + ": matches none of anyOf"; return false; }
    }
    if (const Json* oneof = schema.find("oneOf")) {
        if (!oneof->is_array() || oneof->arr.empty()) { err = path + ": invalid oneOf"; return false; }
        int hits = 0;
        std::string suberr;
        for (const auto& sub : oneof->arr) {
            if (validate_json_schema_impl(v, sub, suberr, steps_left, path, depth + 1)) ++hits;
            if (steps_left < 0) { err = suberr; return false; }
        }
        if (hits != 1) { err = path + ": matched " + std::to_string(hits) + " of oneOf (expected 1)"; return false; }
    }
    if (const Json* en = schema.find("enum")) {
        if (!en->is_array()) { err = path + ": invalid enum"; return false; }
        bool found = false;
        for (const auto& opt : en->arr) {
            if (json_value_equal(v, opt, steps_left)) { found = true; break; }
            if (steps_left < 0) { err = path + ": schema validation step budget exceeded"; return false; }
        }
        if (!found) { err = path + ": value not in enum"; return false; }
    }
    if (const Json* tp = schema.find("type")) {
        bool ok = false;
        if (tp->is_string()) {
            bool known = false;
            ok = json_matches_type(v, tp->as_string(), known);
            if (!known) { err = path + ": unknown type " + tp->as_string(); return false; }
        } else if (tp->is_array() && !tp->arr.empty()) {
            for (const auto& t : tp->arr) {
                if (!t.is_string()) { err = path + ": non-string type entry"; return false; }
                bool known = false;
                if (json_matches_type(v, t.as_string(), known)) { ok = true; break; }
                if (!known) { err = path + ": unknown type " + t.as_string(); return false; }
            }
        } else {
            err = path + ": invalid type constraint";
            return false;
        }
        if (!ok) { err = path + ": wrong type (expected " + json_serialize(*tp) + ")"; return false; }
    }
    if (v.is_object()) {
        if (const Json* req = schema.find("required")) {
            if (!req->is_array()) { err = path + ": invalid non-array required"; return false; }
            for (const auto& rk : req->arr) {
                if (!rk.is_string()) { err = path + ": non-string required entry"; return false; }
                if (!v.find(rk.as_string())) {
                    err = path + ": missing required property '" + rk.as_string() + "'";
                    return false;
                }
            }
        }
        const Json* props = schema.find("properties");
        const Json* addl = schema.find("additionalProperties");
        for (const auto& kv : v.obj) {
            const Json* ps = (props && props->is_object()) ? props->find(kv.first) : nullptr;
            if (ps) {
                if (!validate_json_schema_impl(kv.second, *ps, err, steps_left, path + "." + kv.first, depth + 1))
                    return false;
            } else if (addl) {
                if (addl->is_bool() && !addl->as_bool()) {
                    err = path + ": unexpected additional property '" + kv.first + "'";
                    return false;
                }
                if (addl->is_object() &&
                    !validate_json_schema_impl(kv.second, *addl, err, steps_left, path + "." + kv.first, depth + 1)) {
                    return false;
                }
            }
        }
    }
    if (v.is_array()) {
        if (const Json* items = schema.find("items")) {
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (!validate_json_schema_impl(v.arr[i], *items, err, steps_left,
                                               path + "[" + std::to_string(i) + "]", depth + 1))
                    return false;
            }
        }
    }
    return true;
}

static bool validate_json_schema(const Json& v, const Json& schema, std::string& err,
                                 const std::string& path = "$", int depth = 0) {
    int steps_left = 10000;
    return validate_json_schema_impl(v, schema, err, steps_left, path, depth);
}

static std::string strip_json_fences(std::string s) {
    auto trim = [](std::string& x) {
        size_t a = x.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) { x.clear(); return; }
        size_t b = x.find_last_not_of(" \t\r\n");
        x = x.substr(a, b - a + 1);
    };
    trim(s);
    if (s.rfind("```", 0) == 0 && s.size() >= 6 && s.compare(s.size() - 3, 3, "```") == 0) {
        s.erase(s.size() - 3);
        s.erase(0, 3);
        if (s.rfind("json", 0) == 0 || s.rfind("JSON", 0) == 0) {
            if (s.size() == 4 || s[4] == '\n' || s[4] == '\r' || s[4] == ' ' || s[4] == '\t')
                s.erase(0, 4);
        }
        trim(s);
    }
    return s;
}

// String-aware extraction of the first balanced top-level JSON object {...}.
// Skips quoted prose braces and retries past earlier unclosed '{' (capped).
static std::string extract_balanced_json_object(const std::string& s) {
    bool outer_str = false;
    bool outer_esc = false;
    int unclosed_tries = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        char oc = s[i];
        if (outer_str) {
            if (outer_esc) { outer_esc = false; continue; }
            if (oc == '\\') { outer_esc = true; continue; }
            if (oc == '"') outer_str = false;
            continue;
        }
        if (oc == '"') { outer_str = true; continue; }
        if (oc != '{') continue;
        int depth = 0;
        bool in_str = false;
        bool esc = false;
        for (size_t j = i; j < s.size(); ++j) {
            char c = s[j];
            if (in_str) {
                if (esc) { esc = false; continue; }
                if (c == '\\') { esc = true; continue; }
                if (c == '"') in_str = false;
                continue;
            }
            if (c == '"') { in_str = true; continue; }
            if (c == '{') ++depth;
            else if (c == '}') {
                --depth;
                if (depth == 0) {
                    std::string cand = s.substr(i, j - i + 1);
                    try {
                        Json pj = parse_json(cand);
                        if (pj.is_object()) return cand;
                    } catch (const std::exception&) {
                        // Candidate balanced braces were not valid JSON; keep scanning.
                    }
                    break;
                }
            }
        }
        if (++unclosed_tries >= 64) break;
    }
    return {};
}

bool parse_json_object_text(const std::string& text, std::string& compact, std::string& err) {
    size_t b = 0, e = text.size();
    while (b < e && std::isspace((unsigned char)text[b])) ++b;
    while (e > b && std::isspace((unsigned char)text[e - 1])) --e;
    std::string t = text.substr(b, e - b);
    if (t.empty()) {
        compact = "{}";
        return true;
    }
    Json parsed;
    try {
        parsed = parse_json(t);
    } catch (const std::exception& e) {
        err = std::string("invalid JSON: ") + e.what();
        return false;
    }
    if (!parsed.is_object()) {
        err = "must be a JSON object";
        return false;
    }
    compact = json_serialize(parsed);
    return true;
}

const char* status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 408: return "Request Timeout";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 431: return "Request Header Fields Too Large";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 503: return "Service Unavailable";
        default: return "Error";
    }
}

bool write_all(int fd, const char* data, size_t n) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(CLIENT_TIMEOUT_S);
    size_t off = 0;
    while (off < n) {
        if (g_stop) return false;
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return false;
        auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        int timeout_ms = (rem_ms > 0) ? (int)std::min<int64_t>(rem_ms, 500) : 1;
        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLOUT;
        int pr = ::poll(&pfd, 1, timeout_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pr == 0) continue;
        ssize_t w = ::send(fd, data + off, n - off, 0);
        if (w < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return false;
        }
        if (w == 0) return false;
        off += (size_t)w;
    }
    return true;
}

bool send_response(int fd, int status, const std::string& content_type, const std::string& body,
                   const std::string& extra_headers = "") {
    std::string hdr;
    hdr.reserve(256 + extra_headers.size());
    hdr += "HTTP/1.1 " + std::to_string(status) + " " + status_text(status) + "\r\n";
    hdr += "Content-Type: " + content_type + "\r\n";
    hdr += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    hdr += "Connection: close\r\n";
    if (!extra_headers.empty()) hdr += extra_headers;
    hdr += "\r\n";
    std::string full = hdr;
    full += body;
    return write_all(fd, full.data(), full.size());
}

bool send_error_json(int fd, int status, const std::string& message, const std::string& extra_headers = "") {
    std::string body = "{\"error\":{\"message\":\"" + json_escape(message) +
                       "\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":null}}";
    return send_response(fd, status, "application/json", body, extra_headers);
}

std::string trim_copy(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

std::string lower_ascii(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return s;
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
};

// Returns false if the connection should be closed without a response (err_status==0)
// or if an error response should be sent with err_status/err_msg.
static bool is_http_tchar(unsigned char c) {
    if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
    switch (c) {
        case '!': case '#': case '$': case '%': case '&': case '\'': case '*':
        case '+': case '-': case '.': case '^': case '_': case '`': case '|': case '~':
            return true;
        default:
            return false;
    }
}

static ssize_t recv_with_deadline(int fd, void* buf, size_t len,
                                  std::chrono::steady_clock::time_point deadline,
                                  int& err_status, std::string& err_msg) {
    while (true) {
        if (g_stop) {
            err_status = 503;
            err_msg = "server shutting down";
            return -2;
        }
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            err_status = 408;
            err_msg = "receive timeout";
            return -2;
        }
        auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        int timeout_ms = (rem_ms > 0) ? (int)std::min<int64_t>(rem_ms, 500) : 1;
        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, timeout_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pr == 0) continue;
        ssize_t n = ::recv(fd, buf, len, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                if (std::chrono::steady_clock::now() >= deadline) {
                    err_status = 408;
                    err_msg = "receive timeout";
                    return -2;
                }
                continue;
            }
            return -1;
        }
        return n;
    }
}

bool read_http_request(int fd, HttpRequest& req, int& err_status, std::string& err_msg) {
    err_status = 0;
    err_msg.clear();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(CLIENT_TIMEOUT_S);
    std::string hbuf;
    char tmp[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        hdr_end = hbuf.find("\r\n\r\n");
        if (hdr_end != std::string::npos) break;
        if (hbuf.size() > MAX_HEADER_BYTES + 3) {
            err_status = 431;
            err_msg = "request headers too large";
            return false;
        }
        ssize_t n = recv_with_deadline(fd, tmp, sizeof(tmp), deadline, err_status, err_msg);
        if (n <= 0) return false;
        hbuf.append(tmp, (size_t)n);
        hdr_end = hbuf.find("\r\n\r\n");
        if ((hdr_end == std::string::npos && hbuf.size() > MAX_HEADER_BYTES + 3) ||
            (hdr_end != std::string::npos && hdr_end > MAX_HEADER_BYTES)) {
            err_status = 431;
            err_msg = "request headers too large";
            return false;
        }
    }

    std::string header = hbuf.substr(0, hdr_end);
    std::string rest = hbuf.substr(hdr_end + 4);

    // Request line.
    size_t line_end = header.find("\r\n");
    std::string rline = (line_end == std::string::npos) ? header : header.substr(0, line_end);
    size_t sp1 = rline.find(' ');
    size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : rline.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos || rline.find(' ', sp2 + 1) != std::string::npos) {
        err_status = 400;
        err_msg = "malformed request line";
        return false;
    }
    req.method = rline.substr(0, sp1);
    std::string target = rline.substr(sp1 + 1, sp2 - sp1 - 1);
    std::string version = rline.substr(sp2 + 1);
    if (req.method.empty() || target.empty() || (version != "HTTP/1.0" && version != "HTTP/1.1")) {
        err_status = 400;
        err_msg = "malformed request line";
        return false;
    }
    size_t q = target.find('?');
    req.path = (q == std::string::npos) ? target : target.substr(0, q);

    // Headers.
    bool have_cl = false;
    bool have_te = false;
    uint64_t content_length = 0;
    size_t pos = (line_end == std::string::npos) ? header.size() : line_end + 2;
    while (pos < header.size()) {
        size_t eol = header.find("\r\n", pos);
        std::string line = (eol == std::string::npos) ? header.substr(pos) : header.substr(pos, eol - pos);
        pos = (eol == std::string::npos) ? header.size() : eol + 2;
        if (line.empty()) continue;
        if (line[0] == ' ' || line[0] == '\t') {
            err_status = 400;
            err_msg = "folded header line not supported";
            return false;
        }
        size_t colon = line.find(':');
        if (colon == std::string::npos) {
            err_status = 400;
            err_msg = "malformed header line";
            return false;
        }
        std::string raw_name = line.substr(0, colon);
        if (raw_name.empty()) {
            err_status = 400;
            err_msg = "empty header name";
            return false;
        }
        for (unsigned char hc : raw_name) {
            if (!is_http_tchar(hc)) {
                err_status = 400;
                err_msg = "invalid header name";
                return false;
            }
        }
        std::string key = lower_ascii(std::move(raw_name));
        std::string val = trim_copy(line.substr(colon + 1));
        if (key == "content-length") {
            if (have_cl) {
                err_status = 400;
                err_msg = "duplicate Content-Length header";
                return false;
            }
            if (val.empty() || val.size() > 18) {
                err_status = 400;
                err_msg = "invalid Content-Length";
                return false;
            }
            uint64_t v = 0;
            for (char c : val) {
                if (c < '0' || c > '9') {
                    err_status = 400;
                    err_msg = "invalid Content-Length";
                    return false;
                }
                v = v * 10 + (uint64_t)(c - '0');
                if (v > MAX_BODY_BYTES) {
                    err_status = 413;
                    err_msg = "request body too large";
                    return false;
                }
            }
            have_cl = true;
            content_length = v;
        } else if (key == "transfer-encoding") {
            have_te = true;
            std::string lv = lower_ascii(val);
            if (lv.find("chunked") != std::string::npos) {
                err_status = 501;
                err_msg = "Transfer-Encoding: chunked not supported";
                return false;
            }
            err_status = 400;
            err_msg = "unsupported Transfer-Encoding";
            return false;
        }
    }
    if (have_te && have_cl) {
        err_status = 400;
        err_msg = "conflicting Transfer-Encoding and Content-Length";
        return false;
    }

    if (req.method == "POST") {
        if (!have_cl) {
            err_status = 411;
            err_msg = "Content-Length required";
            return false;
        }
    }
    if (have_cl && content_length > MAX_BODY_BYTES) {
        err_status = 413;
        err_msg = "request body too large";
        return false;
    }

    req.body.clear();
    if (have_cl && content_length > 0 &&
        req.method != "GET" && req.method != "HEAD" &&
        req.method != "DELETE" && req.method != "OPTIONS") {
        req.body.reserve((size_t)content_length);
        size_t take = std::min(rest.size(), (size_t)content_length);
        req.body.append(rest.data(), take);
        while (req.body.size() < (size_t)content_length) {
            size_t want = (size_t)content_length - req.body.size();
            size_t chunk = std::min(want, sizeof(tmp));
            ssize_t n = recv_with_deadline(fd, tmp, chunk, deadline, err_status, err_msg);
            if (n <= 0) return false;
            req.body.append(tmp, (size_t)n);
        }
    }
    return true;
}

struct MicroBatcher;

struct ServerState {
    VkCtx* ctx = nullptr;
    Model* model = nullptr;
    Tokenizer* tok = nullptr;
    std::string model_name;
    std::vector<int32_t> eos_ids; // effective stop ids: model cfg + tokenizer specials
    bool reasoning_parse = true;  // --reasoning-format deepseek (default on)
    std::string reasoning_format = "deepseek";
    int max_seq = DEFAULT_MAX_SEQ;
    long long created = 0;
    std::mutex gen_mutex; // serializes baseline generation (and microbatch stats)
    uint64_t prefix_kv_hits = 0;
    uint64_t prefix_kv_misses = 0;
    // Opt-in IRIS_SERVE_PREFIX_SLOTS=N telemetry (0 = prefix reuse disabled).
    int prefix_slots = 1; // effective prefix-KV pool slots (1 = legacy single slot)
    std::vector<uint64_t> prefix_slot_hits;
    std::vector<uint64_t> prefix_slot_misses;
    uint64_t prefix_slot_switches = 0;
    uint64_t prefix_slot_evictions = 0;
    uint64_t fuzzy_prefix_hits = 0;
    uint64_t fuzzy_saved_tokens = 0;
    uint64_t requests = 0;
    uint64_t chat_requests = 0;
    // Opt-in IRIS_SERVE_MICROBATCH=1 telemetry/state.
    bool microbatch_enabled = false;
    int microbatch_max = 1; // effective B after KV-arena memory guard
    bool microbatch_guard_fallback = false;
    std::shared_ptr<MicroBatcher> batcher;
    std::mutex batcher_mtx;
    uint64_t mb_batches = 0;
    uint64_t mb_max_batch_seen = 0;
    // Opt-in IRIS_SERVE_DFLASH=1 telemetry (aggregated under gen_mutex).
    bool dflash_flag = false; // IRIS_SERVE_DFLASH active at server init
    uint64_t spec_cycles = 0;
    uint64_t spec_drafted = 0;
    uint64_t spec_accepted = 0;
    double spec_draft_ms = 0.0;
    double spec_verify_ms = 0.0;
    // Opt-in IRIS_SERVE_JSON_GRAMMAR=1 (Pod #30): constrained JSON Schema token masking.
    bool json_grammar_enabled = false;
    JsonGrammarVocab json_vocab;
};

struct ChatParams {
    std::vector<ChatMessage> messages;
    std::vector<ToolDef> tools;
    std::string tool_choice = "auto";
    std::string tool_choice_function;
    bool tools_enabled = false; // tools present and tool_choice != "none"
    std::string response_format; // "" (unset), "text", "json_object", "json_schema"
    Json response_schema;        // parsed schema object when response_format=="json_schema"
    std::string response_schema_name;
    std::string response_schema_json;
    int max_tokens = 256;
    bool stream = false;
    bool think = true;
    std::vector<std::string> stop;
    SampleParams sp;
};

struct GenResult {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int computed_tokens = 0;
    int completion_tokens = 0;
    double queue_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double total_ms = 0.0;
    std::string finish_reason = "stop";
    // Speculative DFlash telemetry (zero/false on the base path).
    bool dflash_enabled = false;
    bool spec_sampled = false; // Wave14-A: Leviathan/Chen rejection-sampled path
    int spec_cycles = 0;
    int spec_drafted = 0;
    int spec_accepted = 0;
    double spec_tau = 0.0;
    double spec_accept_rate = 0.0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
};

// Parse an integer-valued JSON number field with validation.
bool json_int_field(const Json& obj, const char* key, int64_t& out, std::string& err) {
    const Json* j = obj.find(key);
    if (!j) return false;
    if (!j->is_number()) {
        err = std::string(key) + " must be a number";
        return false;
    }
    double v = j->as_double();
    if (!std::isfinite(v) || std::floor(v) != v || v < -1e15 || v > 1e15) {
        err = std::string(key) + " must be an integer";
        return false;
    }
    out = (int64_t)v;
    return true;
}

bool json_num_field(const Json& obj, const char* key, double& out, std::string& err) {
    const Json* j = obj.find(key);
    if (!j) return false;
    if (!j->is_number() || !std::isfinite(j->as_double())) {
        err = std::string(key) + " must be a finite number";
        return false;
    }
    out = j->as_double();
    return true;
}

bool parse_chat_params(const Json& root, const Tokenizer& tok, int max_seq, ChatParams& cp, std::string& err) {
    if (!root.is_object()) {
        err = "request body must be a JSON object";
        return false;
    }
    const Json* msgs = root.find("messages");
    if (!msgs || !msgs->is_array() || msgs->arr.empty()) {
        err = "messages must be a non-empty array";
        return false;
    }
    if (msgs->arr.size() > 1024) {
        err = "too many messages";
        return false;
    }
    for (const Json& m : msgs->arr) {
        if (!m.is_object()) {
            err = "each message must be an object";
            return false;
        }
        const Json* role = m.find("role");
        if (!role || !role->is_string()) {
            err = "message.role must be a string";
            return false;
        }
        std::string r = role->as_string();
        if (r != "system" && r != "developer" && r != "user" && r != "assistant" &&
            r != "model" && r != "tool") {
            err = "unsupported message role: " + r;
            return false;
        }
        ChatMessage cm;
        cm.role = r;
        const Json* content = m.find("content");
        bool has_content = false;
        if (content && content->is_string()) {
            cm.content = content->as_string();
            has_content = true;
        } else if (content && content->is_array()) {
            std::string text;
            for (const Json& part : content->arr) {
                if (!part.is_object()) {
                    err = "message.content part must be an object";
                    return false;
                }
                const Json* type = part.find("type");
                const Json* ptext = part.find("text");
                if (!type || !type->is_string() || type->as_string() != "text" || !ptext || !ptext->is_string()) {
                    err = "only text content parts are supported";
                    return false;
                }
                if (!text.empty()) text += "\n";
                text += ptext->as_string();
            }
            cm.content = std::move(text);
            has_content = true;
        } else if (content && !content->is_null()) {
            err = "message.content must be a string or array";
            return false;
        }

        // OpenAI assistant tool_calls (arguments JSON string, or object accepted like llama.cpp).
        const Json* tcs = m.find("tool_calls");
        if (tcs && !tcs->is_null()) {
            if (r != "assistant" && r != "model") {
                err = "message.tool_calls is only allowed on assistant messages";
                return false;
            }
            if (!tcs->is_array()) {
                err = "message.tool_calls must be an array";
                return false;
            }
            if (tcs->arr.size() > 64) {
                err = "too many tool_calls in a message";
                return false;
            }
            for (const Json& tc : tcs->arr) {
                if (!tc.is_object()) {
                    err = "each tool_calls entry must be an object";
                    return false;
                }
                ToolCall out;
                if (const Json* id = tc.find("id")) {
                    if (!id->is_null()) {
                        if (!id->is_string()) { err = "tool_calls[].id must be a string"; return false; }
                        out.id = id->as_string();
                    }
                }
                if (const Json* typ = tc.find("type")) {
                    if (!typ->is_string() || typ->as_string() != "function") {
                        err = "tool_calls[].type must be \"function\"";
                        return false;
                    }
                }
                const Json* fn = tc.find("function");
                if (!fn || !fn->is_object()) {
                    err = "tool_calls[].function must be an object";
                    return false;
                }
                const Json* name = fn->find("name");
                if (!name || !name->is_string() || name->as_string().empty()) {
                    err = "tool_calls[].function.name must be a non-empty string";
                    return false;
                }
                out.name = name->as_string();
                const Json* args = fn->find("arguments");
                if (!args || args->is_null()) {
                    out.arguments = "{}";
                } else if (args->is_string()) {
                    std::string jerr;
                    if (!parse_json_object_text(args->as_string(), out.arguments, jerr)) {
                        err = "tool_calls[].function.arguments " + jerr;
                        return false;
                    }
                } else if (args->is_object()) {
                    out.arguments = json_serialize(*args);
                } else {
                    err = "tool_calls[].function.arguments must be a JSON string";
                    return false;
                }
                cm.tool_calls.push_back(std::move(out));
            }
        }

        if (r == "assistant" || r == "model") {
            const Json* rs = m.find("reasoning");
            if (rs && rs->is_string() && !rs->as_string().empty()) cm.reasoning_content = rs->as_string();
            if (const Json* rc = m.find("reasoning_content")) {
                if (rc->is_string() && cm.reasoning_content.empty()) cm.reasoning_content = rc->as_string();
            }
        }

        if (r == "tool") {
            if (!has_content) {
                err = "tool message requires content";
                return false;
            }
            if (const Json* id = m.find("tool_call_id")) {
                if (!id->is_null()) {
                    if (!id->is_string()) { err = "message.tool_call_id must be a string"; return false; }
                    cm.tool_call_id = id->as_string();
                }
            }
            if (const Json* nm = m.find("name")) {
                if (!nm->is_null()) {
                    if (!nm->is_string()) { err = "message.name must be a string"; return false; }
                    cm.name = nm->as_string();
                }
            }
        } else if (!has_content) {
            // OpenAI assistant tool calls may omit content; everything else needs content.
            if (!((r == "assistant" || r == "model") && !cm.tool_calls.empty())) {
                err = "message.content is required";
                return false;
            }
        }
        cp.messages.push_back(std::move(cm));
    }

    // OpenAI tools: [{type:"function", function:{name, description, parameters}}]
    if (const Json* tools = root.find("tools")) {
        if (!tools->is_null()) {
            if (!tools->is_array()) {
                err = "tools must be an array";
                return false;
            }
            if (tools->arr.size() > 128) {
                err = "too many tools";
                return false;
            }
            for (const Json& t : tools->arr) {
                if (!t.is_object()) {
                    err = "each tool must be an object";
                    return false;
                }
                if (const Json* typ = t.find("type")) {
                    if (!typ->is_string() || typ->as_string() != "function") {
                        err = "tools[].type must be \"function\"";
                        return false;
                    }
                }
                const Json* fn = t.find("function");
                if (!fn || !fn->is_object()) {
                    err = "tools[].function must be an object";
                    return false;
                }
                const Json* name = fn->find("name");
                if (!name || !name->is_string() || name->as_string().empty()) {
                    err = "tools[].function.name must be a non-empty string";
                    return false;
                }
                ToolDef td;
                td.name = name->as_string();
                if (const Json* desc = fn->find("description")) {
                    if (!desc->is_null()) {
                        if (!desc->is_string()) { err = "tools[].function.description must be a string"; return false; }
                        td.description = desc->as_string();
                    }
                }
                if (const Json* params = fn->find("parameters")) {
                    if (!params->is_null()) {
                        if (!params->is_object()) {
                            err = "tools[].function.parameters must be an object";
                            return false;
                        }
                        td.parameters = *params;
                    }
                }
                cp.tools.push_back(std::move(td));
            }
        }
    }

    // OpenAI tool_choice: "auto" | "none" | "required" | {type:"function", function:{name}}
    if (const Json* tc = root.find("tool_choice")) {
        if (!tc->is_null()) {
            if (tc->is_string()) {
                std::string v = tc->as_string();
                if (v != "auto" && v != "none" && v != "required") {
                    err = "tool_choice must be auto, none, or required";
                    return false;
                }
                cp.tool_choice = v;
            } else if (tc->is_object()) {
                const Json* typ = tc->find("type");
                if (!typ || !typ->is_string() || typ->as_string() != "function") {
                    err = "tool_choice object must have type \"function\"";
                    return false;
                }
                const Json* fn = tc->find("function");
                if (!fn || !fn->is_object()) {
                    err = "tool_choice.function must be an object";
                    return false;
                }
                const Json* name = fn->find("name");
                if (!name || !name->is_string() || name->as_string().empty()) {
                    err = "tool_choice.function.name must be a non-empty string";
                    return false;
                }
                cp.tool_choice = "function";
                cp.tool_choice_function = name->as_string();
            } else {
                err = "tool_choice must be a string or object";
                return false;
            }
        }
    }
    // Enforce named tool_choice against the declared tool set (OpenAI returns
    // 400 for an unknown function name). "required"/"function" have no grammar
    // engine here: named filters the exposed declarations, while the model is
    // still responsible for emitting the call.
    if (cp.tool_choice == "function") {
        bool found = false;
        for (const auto& t : cp.tools) {
            if (t.name == cp.tool_choice_function) { found = true; break; }
        }
        if (!found) {
            err = "tool_choice.function.name does not match any declared tool";
            return false;
        }
    }
    cp.tools_enabled = !cp.tools.empty() && cp.tool_choice != "none";

    // OpenAI response_format: {"type":"json_object"} or {"type":"json_schema","json_schema":{...}}
    if (const Json* rf = root.find("response_format")) {
        if (!rf->is_null()) {
            if (!rf->is_object()) {
                err = "response_format must be an object";
                return false;
            }
            const Json* typ = rf->find("type");
            if (!typ || !typ->is_string()) {
                err = "response_format.type must be a string";
                return false;
            }
            std::string v = typ->as_string();
            if (v == "json_object" || v == "text") {
                cp.response_format = v;
            } else if (v == "json_schema") {
                const Json* js = rf->find("json_schema");
                if (!js || !js->is_object()) {
                    err = "response_format.json_schema must be an object";
                    return false;
                }
                const Json* schema = js->find("schema");
                if (!schema || !schema->is_object()) {
                    err = "response_format.json_schema.schema must be an object";
                    return false;
                }
                if (!validate_schema_supported(*schema, err)) {
                    err = "unsupported response_format.json_schema: " + err;
                    return false;
                }
                std::string sj = json_serialize(*schema);
                if (sj.size() > 32768u) {
                    err = "response_format.json_schema.schema exceeds 32768 bytes";
                    return false;
                }
                if (const Json* nm = js->find("name")) {
                    if (!nm->is_string()) {
                        err = "response_format.json_schema.name must be a string";
                        return false;
                    }
                    if (nm->as_string().size() > 128u) {
                        err = "response_format.json_schema.name exceeds 128 bytes";
                        return false;
                    }
                    cp.response_schema_name = sanitize_control_markers(nm->as_string());
                }
                Json safe_schema = *schema;
                sanitize_schema_strings(safe_schema);
                if (!validate_schema_supported(safe_schema, err)) {
                    err = "unsupported response_format.json_schema: " + err;
                    return false;
                }
                cp.response_schema = std::move(safe_schema);
                cp.response_schema_json = json_serialize(cp.response_schema);
                if (cp.response_schema_json.size() > 32768u) {
                    err = "response_format.json_schema.schema exceeds 32768 bytes";
                    return false;
                }
                cp.response_format = v;
            } else {
                err = "unsupported response_format.type: " + v;
                return false;
            }
        }
    }

    if (const Json* st = root.find("stream")) {
        if (!st->is_bool()) {
            err = "stream must be a boolean";
            return false;
        }
        cp.stream = st->as_bool();
    }
    if (const Json* n = root.find("n")) {
        if (!n->is_number() || n->as_double() != 1.0) {
            err = "only n=1 is supported";
            return false;
        }
    }
    if (const Json* th = root.find("enable_thinking")) {
        if (!th->is_bool()) {
            err = "enable_thinking must be a boolean";
            return false;
        }
        cp.think = th->as_bool();
    }
    if (const Json* ck = root.find("chat_template_kwargs")) {
        if (!ck->is_object()) {
            err = "chat_template_kwargs must be an object";
            return false;
        }
        if (const Json* eth = ck->find("enable_thinking")) {
            if (!eth->is_bool()) {
                err = "chat_template_kwargs.enable_thinking must be a boolean";
                return false;
            }
            cp.think = eth->as_bool();
        }
    }

    if (const Json* stp = root.find("stop")) {
        if (stp->is_string()) {
            std::string s = stp->as_string();
            if (s.size() > 256) {
                err = "stop sequence too long (max 256 bytes)";
                return false;
            }
            if (!s.empty()) cp.stop.push_back(s);
        } else if (stp->is_array()) {
            if (stp->arr.size() > 16) {
                err = "too many stop sequences (max 16)";
                return false;
            }
            for (const Json& elem : stp->arr) {
                if (!elem.is_string()) {
                    err = "stop array elements must be strings";
                    return false;
                }
                std::string s = elem.as_string();
                if (s.empty()) continue;
                if (s.size() > 256) {
                    err = "stop sequence too long (max 256 bytes)";
                    return false;
                }
                cp.stop.push_back(s);
            }
        } else if (!stp->is_null()) {
            err = "stop must be a string or an array of strings";
            return false;
        }
    }

    // max_tokens / max_completion_tokens (default 256, clamped to remaining context).
    int64_t max_tokens = 256;
    std::string jerr;
    int64_t v = 0;
    if (json_int_field(root, "max_tokens", v, jerr)) max_tokens = v;
    else if (!jerr.empty()) { err = jerr; return false; }
    if (root.find("max_completion_tokens")) {
        if (json_int_field(root, "max_completion_tokens", v, jerr)) max_tokens = v;
        else if (!jerr.empty()) { err = jerr; return false; }
    }
    if (max_tokens <= 0 || max_tokens > max_seq) {
        err = "max_tokens out of range";
        return false;
    }
    cp.max_tokens = (int)max_tokens;

    double dv = 0.0;
    if (json_num_field(root, "temperature", dv, jerr)) {
        if (dv < 0.0 || dv > 100.0) { err = "temperature out of range"; return false; }
        cp.sp.temp = (float)dv;
    } else if (!jerr.empty()) { err = jerr; return false; }
    if (json_num_field(root, "top_p", dv, jerr)) {
        if (!(dv > 0.0 && dv <= 1.0)) { err = "top_p out of range"; return false; }
        cp.sp.top_p = (float)dv;
    } else if (!jerr.empty()) { err = jerr; return false; }
    if (root.find("top_k")) {
        if (json_int_field(root, "top_k", v, jerr)) {
            if (v < 0 || v > 1000000000) { err = "top_k out of range"; return false; }
            cp.sp.top_k = (int)v;
        } else if (!jerr.empty()) { err = jerr; return false; }
    }
    if (json_num_field(root, "min_p", dv, jerr)) {
        if (dv < 0.0 || dv > 1.0) { err = "min_p out of range"; return false; }
        cp.sp.min_p = (float)dv;
    } else if (!jerr.empty()) { err = jerr; return false; }
    if (json_num_field(root, "repeat_penalty", dv, jerr)) {
        if (!(dv > 0.0) || dv > 1000.0) { err = "repeat_penalty out of range"; return false; }
        cp.sp.repeat_penalty = (float)dv;
    } else if (!jerr.empty()) { err = jerr; return false; }
    if (root.find("seed")) {
        if (json_int_field(root, "seed", v, jerr)) {
            if (v < 0) { err = "seed must be non-negative"; return false; }
            cp.sp.seed = (uint64_t)v;
        } else if (!jerr.empty()) { err = jerr; return false; }
    } else {
        static std::atomic<uint64_t> s_seed_seq{1};
        uint64_t x = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^
                     (s_seed_seq.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x = x ^ (x >> 31);
        cp.sp.seed = x;
    }
    (void)tok;
    return true;
}

std::string build_usage_json(const GenResult& gr) {
    int total = gr.prompt_tokens + gr.completion_tokens;
    return "{\"prompt_tokens\":" + std::to_string(gr.prompt_tokens) +
           ",\"completion_tokens\":" + std::to_string(gr.completion_tokens) +
           ",\"total_tokens\":" + std::to_string(total) +
           ",\"cached_tokens\":" + std::to_string(gr.cached_tokens) +
           ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(gr.cached_tokens) + "}}";
}

std::string build_timings_json(const GenResult& gr) {
    double prefill_s = gr.prefill_ms / 1000.0;
    double decode_s = gr.decode_ms / 1000.0;
    double prefill_tps = (prefill_s > 0.0) ? (double)gr.computed_tokens / prefill_s : 0.0;
    double decode_tps = (decode_s > 0.0) ? (double)gr.completion_tokens / decode_s : 0.0;
    return "{\"queue_ms\":" + jnum(gr.queue_ms) +
           ",\"prefill_ms\":" + jnum(gr.prefill_ms) +
           ",\"prefill_tokens\":" + std::to_string(gr.computed_tokens) +
           ",\"prefill_tokens_per_second\":" + jnum(prefill_tps) +
           ",\"decode_ms\":" + jnum(gr.decode_ms) +
           ",\"decode_tokens\":" + std::to_string(gr.completion_tokens) +
           ",\"decode_tokens_per_second\":" + jnum(decode_tps) +
           ",\"total_ms\":" + jnum(gr.total_ms) +
           ",\"cached_tokens\":" + std::to_string(gr.cached_tokens) +
           ",\"prompt_tokens\":" + std::to_string(gr.prompt_tokens) +
           ",\"dflash_enabled\":" + std::string(gr.dflash_enabled ? "true" : "false") +
           ",\"spec_cycles\":" + std::to_string(gr.spec_cycles) +
           ",\"spec_tau\":" + jnum(gr.spec_tau) +
           ",\"spec_accept_rate\":" + jnum(gr.spec_accept_rate) +
           ",\"draft_ms\":" + jnum(gr.draft_ms) +
           ",\"verify_ms\":" + jnum(gr.verify_ms) + "}";
}

// Effective EOS set: model cfg eos_ids plus the tokenizer's special/added stop
// tokens. The IRIS model config for Nemotron only lists eos_token_id=1 (<eos>);
// the chat template terminates model turns with <turn|> (token 106), so relying
// on cfg.eos_ids alone leaks <turn|> text and keeps generating to max_tokens.
std::vector<int32_t> build_eos_ids(const Cfg& cfg, const Tokenizer& tok) {
    std::vector<int32_t> ids;
    auto add = [&](int32_t id) {
        if (id < 0) return;
        for (int32_t e : ids) if (e == id) return;
        ids.push_back(id);
    };
    for (int e : cfg.eos_ids) add((int32_t)e);
    add(tok.eos_id);
    static const char* kStopSpecials[] = {
        "<turn|>", "<eos>", "</s>", "<|endoftext|>", "<|im_end|>",
        "<end_of_turn>", "<end_of_text>", "<|end|>",
    };
    for (const char* name : kStopSpecials) {
        auto it = tok.vocab.find(name);
        if (it != tok.vocab.end()) add(it->second);
    }
    if (ids.empty()) { add(1); add(106); }
    return ids;
}

bool is_eos_token(const std::vector<int32_t>& eos_ids, int tok) {
    for (int32_t e : eos_ids) if (e == tok) return true;
    return false;
}

// ---------------------------------------------------------------------------
// Reasoning-channel parser (<|channel>thought\n ... <channel|>) matching the
// Gemma4/Nemotron chat template and llama-server --reasoning-format deepseek.
// ---------------------------------------------------------------------------
const std::string kReasoningOpen = "<|channel>";
const std::string kReasoningClose = "<channel|>";

struct ReasoningText {
    std::string reasoning;
    std::string content;
};

// Validates and buffers incomplete trailing multi-byte UTF-8 sequences across
// streamed tokens, replacing invalid byte sequences with U+FFFD so json_escape()
// never emits malformed UTF-8.
class Utf8StreamBuffer {
public:
    std::string push(const std::string& bytes) {
        if (bytes.empty()) return {};
        if (pending_.empty()) {
            bool all_ascii = true;
            for (unsigned char c : bytes) {
                if (c >= 0x80u) { all_ascii = false; break; }
            }
            if (all_ascii) return bytes;
        }
        pending_ += bytes;
        std::string out;
        out.reserve(pending_.size());
        size_t i = 0;
        const size_t n = pending_.size();
        while (i < n) {
            unsigned char b0 = (unsigned char)pending_[i];
            if (b0 < 0x80u) {
                out.push_back((char)b0);
                ++i;
                continue;
            }
            if (b0 >= 0xC2u && b0 <= 0xDFu) {
                if (i + 2 > n) break; // incomplete valid prefix
                unsigned char b1 = (unsigned char)pending_[i + 1];
                if ((b1 & 0xC0u) == 0x80u) {
                    out.append(pending_, i, 2);
                    i += 2;
                } else {
                    out.append("\xEF\xBF\xBD", 3);
                    ++i;
                }
                continue;
            }
            if (b0 >= 0xE0u && b0 <= 0xEFu) {
                if (i + 1 < n) {
                    unsigned char b1 = (unsigned char)pending_[i + 1];
                    bool b1_ok = ((b1 & 0xC0u) == 0x80u) &&
                                 !(b0 == 0xE0u && b1 < 0xA0u) &&
                                 !(b0 == 0xEDu && b1 > 0x9Fu);
                    if (!b1_ok) {
                        out.append("\xEF\xBF\xBD", 3);
                        ++i;
                        continue;
                    }
                    if (i + 2 < n) {
                        unsigned char b2 = (unsigned char)pending_[i + 2];
                        if ((b2 & 0xC0u) == 0x80u) {
                            out.append(pending_, i, 3);
                            i += 3;
                        } else {
                            out.append("\xEF\xBF\xBD", 3);
                            i += 2;
                        }
                        continue;
                    }
                }
                break; // incomplete valid 3-byte prefix
            }
            if (b0 >= 0xF0u && b0 <= 0xF4u) {
                if (i + 1 < n) {
                    unsigned char b1 = (unsigned char)pending_[i + 1];
                    bool b1_ok = ((b1 & 0xC0u) == 0x80u) &&
                                 !(b0 == 0xF0u && b1 < 0x90u) &&
                                 !(b0 == 0xF4u && b1 > 0x8Fu);
                    if (!b1_ok) {
                        out.append("\xEF\xBF\xBD", 3);
                        ++i;
                        continue;
                    }
                    if (i + 2 < n) {
                        unsigned char b2 = (unsigned char)pending_[i + 2];
                        if ((b2 & 0xC0u) != 0x80u) {
                            out.append("\xEF\xBF\xBD", 3);
                            i += 2;
                            continue;
                        }
                        if (i + 3 < n) {
                            unsigned char b3 = (unsigned char)pending_[i + 3];
                            if ((b3 & 0xC0u) == 0x80u) {
                                out.append(pending_, i, 4);
                                i += 4;
                            } else {
                                out.append("\xEF\xBF\xBD", 3);
                                i += 3;
                            }
                            continue;
                        }
                    }
                }
                break; // incomplete valid 4-byte prefix
            }
            // Invalid lead or lone continuation byte.
            out.append("\xEF\xBF\xBD", 3);
            ++i;
        }
        pending_.erase(0, i);
        return out;
    }
    std::string flush() {
        if (pending_.empty()) return {};
        pending_.clear();
        return "\xEF\xBF\xBD";
    }
private:
    std::string pending_;
};

// Returns largest prefix length <= max_len that does not split a multi-byte
// UTF-8 sequence when slicing a sliding lookahead buffer.
static size_t utf8_safe_prefix_len(const std::string& s, size_t max_len) {
    if (max_len == 0 || max_len >= s.size()) return max_len;
    size_t pos = max_len;
    size_t stepped = 0;
    while (pos > 0 && stepped < 4 &&
           (((unsigned char)s[pos] & 0xC0u) == 0x80u)) {
        --pos;
        ++stepped;
    }
    return (stepped == 4) ? max_len : pos;
}

[[maybe_unused]] ReasoningText split_reasoning_text(const std::string& raw) {
    ReasoningText out;
    out.content = raw;
    size_t lead = 0;
    while (lead < raw.size() &&
           (raw[lead] == ' ' || raw[lead] == '\t' || raw[lead] == '\r' || raw[lead] == '\n')) {
        ++lead;
    }
    if (raw.size() - lead >= kReasoningOpen.size() &&
        raw.compare(lead, kReasoningOpen.size(), kReasoningOpen) == 0) {
        size_t nl = raw.find('\n', lead + kReasoningOpen.size());
        if (nl != std::string::npos) {
            std::string name = trim_copy(raw.substr(lead + kReasoningOpen.size(), nl - (lead + kReasoningOpen.size())));
            if (name == "thought") {
                size_t body = nl + 1;
                size_t close = raw.find(kReasoningClose, body);
                if (close == std::string::npos) {
                    out.reasoning = raw.substr(body);
                    out.content.clear();
                } else {
                    out.reasoning = raw.substr(body, close - body);
                    out.content = raw.substr(close + kReasoningClose.size());
                }
                return out;
            }
        }
    }
    return out;
}

// Incremental parser: emits reasoning_content during the thought channel and
// content after <channel|>. Keeps only the minimal lookahead window needed to
// recognize markers split across token fragments.
class ReasoningStreamParser {
public:
    using Fn = std::function<void(const std::string&)>;

    explicit ReasoningStreamParser(bool initial_reasoning = false)
        : state_(initial_reasoning ? Reasoning : Start) {}

    void feed(const std::string& frag, const Fn& on_reasoning, const Fn& on_content) {
        if (frag.empty()) return;
        buf_ += frag;
        for (;;) {
            if (state_ == Start) {
                if (buf_.empty()) return;
                size_t nw = 0;
                while (nw < buf_.size() &&
                       (buf_[nw] == ' ' || buf_[nw] == '\t' || buf_[nw] == '\r' || buf_[nw] == '\n')) {
                    ++nw;
                }
                if (nw == buf_.size()) return; // wait for first non-whitespace byte
                size_t avail = buf_.size() - nw;
                if (avail < kReasoningOpen.size() &&
                    kReasoningOpen.compare(0, avail, buf_, nw, avail) == 0)
                    return; // still could be the opening marker
                if (avail >= kReasoningOpen.size() &&
                    buf_.compare(nw, kReasoningOpen.size(), kReasoningOpen) == 0) {
                    buf_.erase(0, nw + kReasoningOpen.size());
                    state_ = Header;
                    continue;
                }
                state_ = Content;
                continue;
            }
            if (state_ == Header) {
                size_t nl = buf_.find('\n');
                if (nl == std::string::npos) return; // wait for channel name
                std::string name = trim_copy(buf_.substr(0, nl));
                buf_.erase(0, nl + 1);
                state_ = (name == "thought") ? Reasoning : Content;
                continue;
            }
            if (state_ == Reasoning) {
                size_t close = buf_.find(kReasoningClose);
                if (close != std::string::npos) {
                    emit(on_reasoning, buf_.substr(0, close));
                    buf_.erase(0, close + kReasoningClose.size());
                    state_ = Content;
                    continue;
                }
                size_t keep = kReasoningClose.size() > 1 ? kReasoningClose.size() - 1 : 0;
                if (buf_.size() > keep) {
                    size_t n = utf8_safe_prefix_len(buf_, buf_.size() - keep);
                    if (n > 0) {
                        emit(on_reasoning, buf_.substr(0, n));
                        buf_.erase(0, n);
                    }
                }
                return;
            }
            // Content: pass everything through unchanged.
            emit(on_content, buf_);
            buf_.clear();
            return;
        }
    }

    void flush(const Fn& on_reasoning, const Fn& on_content) {
        if (buf_.empty()) return;
        if (state_ == Header) {
            buf_.clear();
            return;
        }
        if (state_ == Reasoning) emit(on_reasoning, buf_);
        else emit(on_content, buf_);
        buf_.clear();
    }

private:
    enum State { Start, Header, Reasoning, Content };
    State state_ = Start;
    std::string buf_;

    static void emit(const Fn& fn, const std::string& s) {
        if (!s.empty() && fn) fn(s);
    }
};

// ---------------------------------------------------------------------------
// Tool-calling output parser for the Gemma4/Nemotron native syntax:
//   <|channel>thought\n ... <channel|>   (or <|tool_call> as thinking end)
//   <|tool_call>call:NAME{key:<|"|>val<|"|>,...}<tool_call|>
//   <|tool_response>   (turn terminus after a tool call; suppressed)
// Arguments are converted to a JSON object string and validated with parse_json.
// ---------------------------------------------------------------------------
class Gemma4ArgsParser {
public:
    explicit Gemma4ArgsParser(const std::string& s) : s_(s) {}

    bool parse_object_root(Json& out) {
        skip_ws();
        out = parse_object();
        if (!ok_) return false;
        skip_ws();
        return p_ == s_.size() && out.is_object();
    }

private:
    const std::string& s_;
    size_t p_ = 0;
    bool ok_ = true;
    int depth_ = 0;
    static constexpr int kMaxDepth = 64;

    struct DepthScope {
        int& d;
        explicit DepthScope(int& depth) : d(depth) { ++d; }
        ~DepthScope() { --d; }
    };

    void skip_ws() {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\n' || s_[p_] == '\r' || s_[p_] == '\t'))
            ++p_;
    }
    bool starts(const char* lit) const {
        size_t n = std::strlen(lit);
        return p_ + n <= s_.size() && s_.compare(p_, n, lit) == 0;
    }
    char cur() const { return p_ < s_.size() ? s_[p_] : '\0'; }
    bool consume(const char* lit) {
        if (!starts(lit)) { ok_ = false; return false; }
        p_ += std::strlen(lit);
        return true;
    }
    static void append_utf8_cp(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) out.push_back((char)cp);
        else if (cp <= 0x7FF) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }
    uint32_t parse_hex4() {
        if (s_.size() - p_ < 4) { ok_ = false; return 0; }
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[p_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else { ok_ = false; return 0; }
        }
        return v;
    }
    Json parse_gemma_string() {
        Json j;
        j.type = Json::Type::String;
        if (!consume("<|\"|>")) return j;
        size_t end = s_.find("<|\"|>", p_);
        if (end == std::string::npos) { ok_ = false; return j; }
        j.str = s_.substr(p_, end - p_);
        p_ = end + 5;
        return j;
    }
    Json parse_json_string() {
        Json j;
        j.type = Json::Type::String;
        if (cur() != '"') { ok_ = false; return j; }
        ++p_;
        while (p_ < s_.size()) {
            unsigned char c = (unsigned char)s_[p_++];
            if (c == '"') return j;
            if (c == '\\') {
                if (p_ >= s_.size()) { ok_ = false; return j; }
                char e = s_[p_++];
                switch (e) {
                    case '"': j.str.push_back('"'); break;
                    case '\\': j.str.push_back('\\'); break;
                    case '/': j.str.push_back('/'); break;
                    case 'b': j.str.push_back('\b'); break;
                    case 'f': j.str.push_back('\f'); break;
                    case 'n': j.str.push_back('\n'); break;
                    case 'r': j.str.push_back('\r'); break;
                    case 't': j.str.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (!ok_) return j;
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (s_.size() - p_ < 6 || s_[p_] != '\\' || s_[p_ + 1] != 'u') {
                                ok_ = false;
                                return j;
                            }
                            p_ += 2;
                            uint32_t lo = parse_hex4();
                            if (!ok_ || lo < 0xDC00 || lo > 0xDFFF) {
                                ok_ = false;
                                return j;
                            }
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            ok_ = false;
                            return j;
                        }
                        append_utf8_cp(j.str, cp);
                        break;
                    }
                    default: ok_ = false; return j;
                }
            } else {
                j.str.push_back((char)c);
            }
        }
        ok_ = false;
        return j;
    }
    std::string parse_key() {
        skip_ws();
        if (starts("<|\"|>")) return parse_gemma_string().str;
        if (cur() == '"') return parse_json_string().str;
        size_t start = p_;
        while (p_ < s_.size()) {
            unsigned char c = (unsigned char)s_[p_];
            if (c == ':' || std::isspace(c) || c == '{' || c == '}' || c == '[' || c == ']' || c == ',')
                break;
            ++p_;
        }
        if (p_ == start) { ok_ = false; return std::string(); }
        return s_.substr(start, p_ - start);
    }
    Json parse_number() {
        size_t start = p_;
        if (cur() == '-') ++p_;
        if (p_ >= s_.size()) { ok_ = false; return Json(); }
        if (s_[p_] == '0') {
            ++p_;
            if (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') { ok_ = false; return Json(); }
        } else if (s_[p_] >= '1' && s_[p_] <= '9') {
            while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
        } else {
            ok_ = false;
            return Json();
        }
        if (p_ < s_.size() && s_[p_] == '.') {
            ++p_;
            size_t fd = 0;
            while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') { ++p_; ++fd; }
            if (fd == 0) { ok_ = false; return Json(); }
        }
        if (p_ < s_.size() && (s_[p_] == 'e' || s_[p_] == 'E')) {
            ++p_;
            if (p_ < s_.size() && (s_[p_] == '+' || s_[p_] == '-')) ++p_;
            size_t ed = 0;
            while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') { ++p_; ++ed; }
            if (ed == 0) { ok_ = false; return Json(); }
        }
        std::string tok = s_.substr(start, p_ - start);
        errno = 0;
        char* ep = nullptr;
        double val = std::strtod(tok.c_str(), &ep);
        if (ep != tok.c_str() + tok.size() || errno == ERANGE || !std::isfinite(val)) {
            ok_ = false;
            return Json();
        }
        Json j;
        j.type = Json::Type::Number;
        j.num = val;
        return j;
    }
    Json parse_value() {
        skip_ws();
        if (p_ >= s_.size()) { ok_ = false; return Json(); }
        char c = s_[p_];
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (starts("<|\"|>")) return parse_gemma_string();
        if (c == '"') return parse_json_string();
        if (starts("true")) {
            p_ += 4;
            Json j; j.type = Json::Type::Bool; j.b = true; return j;
        }
        if (starts("false")) {
            p_ += 5;
            Json j; j.type = Json::Type::Bool; j.b = false; return j;
        }
        if (starts("null")) {
            p_ += 4;
            Json j; j.type = Json::Type::Null; return j;
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        ok_ = false;
        return Json();
    }
    Json parse_array() {
        DepthScope ds(depth_);
        if (depth_ > kMaxDepth) { ok_ = false; return Json(); }
        Json j;
        j.type = Json::Type::Array;
        if (!consume("[")) return j;
        skip_ws();
        if (cur() == ']') { ++p_; return j; }
        while (ok_ && p_ < s_.size()) {
            j.arr.push_back(parse_value());
            if (!ok_) return j;
            skip_ws();
            if (cur() == ',') { ++p_; continue; }
            if (cur() == ']') { ++p_; return j; }
            ok_ = false;
            return j;
        }
        ok_ = false;
        return j;
    }
    Json parse_object() {
        DepthScope ds(depth_);
        if (depth_ > kMaxDepth) { ok_ = false; return Json(); }
        Json j;
        j.type = Json::Type::Object;
        if (!consume("{")) return j;
        skip_ws();
        if (cur() == '}') { ++p_; return j; }
        while (ok_ && p_ < s_.size()) {
            std::string key = parse_key();
            if (!ok_) return j;
            skip_ws();
            if (cur() != ':') { ok_ = false; return j; }
            ++p_;
            Json val = parse_value();
            if (!ok_) return j;
            j.obj.emplace_back(std::move(key), std::move(val));
            skip_ws();
            if (cur() == ',') { ++p_; continue; }
            if (cur() == '}') { ++p_; return j; }
            ok_ = false;
            return j;
        }
        ok_ = false;
        return j;
    }
};

// Parse "<call:NAME{args}>" block body (without <|tool_call> / <tool_call|>).
bool parse_tool_call_body(const std::string& body, std::string& name_out, std::string& args_out) {
    size_t p = 0;
    auto skip_ws = [&](size_t& i) {
        while (i < body.size() && (body[i] == ' ' || body[i] == '\n' || body[i] == '\r' || body[i] == '\t'))
            ++i;
    };
    skip_ws(p);
    if (body.compare(p, 5, "call:") != 0) return false;
    p += 5;
    size_t ns = p;
    while (p < body.size()) {
        unsigned char c = (unsigned char)body[p];
        if (std::isalnum(c) || c == '_' || c == '-' || c == '.') ++p;
        else break;
    }
    if (p == ns) return false;
    name_out = body.substr(ns, p - ns);
    skip_ws(p);
    if (p >= body.size() || body[p] != '{') return false;
    size_t i = p;
    int depth = 0;
    while (i < body.size()) {
        if (body.compare(i, 5, "<|\"|>") == 0) {
            size_t end = body.find("<|\"|>", i + 5);
            if (end == std::string::npos) return false;
            i = end + 5;
            continue;
        }
        char c = body[i];
        if (c == '"') {
            ++i;
            while (i < body.size() && body[i] != '"') {
                if (body[i] == '\\' && i + 1 < body.size()) ++i;
                ++i;
            }
            if (i >= body.size()) return false;
            ++i;
            continue;
        }
        if (c == '{') ++depth;
        else if (c == '}') {
            --depth;
            if (depth == 0) { ++i; break; }
        }
        ++i;
    }
    if (depth != 0) return false;
    std::string obj_text = body.substr(p, i - p);
    size_t tail = i;
    skip_ws(tail);
    if (tail != body.size()) return false;

    // Prefer direct standard JSON when the model emitted it; otherwise parse
    // the native Gemma4 form (unquoted keys, <|"|> string delimiters).
    try {
        Json j = parse_json(obj_text);
        if (j.is_object()) {
            args_out = json_serialize(j);
            Json chk = parse_json(args_out);
            if (chk.is_object()) return true;
        }
    } catch (const std::exception&) {
    }
    Gemma4ArgsParser gp(obj_text);
    Json j;
    if (!gp.parse_object_root(j) || !j.is_object()) return false;
    std::string compact = json_serialize(j);
    try {
        Json chk = parse_json(compact);
        if (!chk.is_object()) return false;
        args_out = json_serialize(chk);
    } catch (const std::exception&) {
        return false;
    }
    return true;
}

class ToolOutputParser {
public:
    using Fn = std::function<void(const std::string&)>;
    using FnTool = std::function<void(const std::string&, const std::string&)>;

    explicit ToolOutputParser(bool initial_reasoning)
        : state_(initial_reasoning ? Reasoning : Start) {}

    void set_callbacks(Fn on_reasoning, Fn on_content, FnTool on_tool) {
        on_reasoning_ = std::move(on_reasoning);
        on_content_ = std::move(on_content);
        on_tool_ = std::move(on_tool);
    }

    void feed(const std::string& frag) {
        if (frag.empty() || state_ == Done) return;
        buf_ += frag;
        process();
    }

    void flush() {
        if (state_ == Done) { buf_.clear(); return; }
        if (!buf_.empty()) {
            if (state_ == Header) {
                buf_.clear();
            } else if (state_ == Reasoning) {
                emit_reasoning(buf_);
            } else if (state_ == ToolCall) {
                had_invalid_ = true;
                emit_content(buf_);
            } else {
                emit_content(buf_);
            }
            buf_.clear();
        }
        if (state_ == ToolCall) had_invalid_ = true;
        state_ = Done;
    }

    bool terminal() const { return state_ == Done; }
    bool had_invalid_tool_call() const { return had_invalid_; }

private:
    enum State { Start, Header, Reasoning, Content, ToolCall, Done };
    State state_;
    std::string buf_;
    Fn on_reasoning_, on_content_;
    FnTool on_tool_;
    bool had_invalid_ = false;

    static constexpr size_t npos = std::string::npos;

    void emit_reasoning(const std::string& s) {
        if (!s.empty() && on_reasoning_) on_reasoning_(s);
    }
    void emit_content(const std::string& s) {
        if (!s.empty() && on_content_) on_content_(s);
    }
    void emit_tool(const std::string& name, const std::string& args) {
        if (on_tool_) on_tool_(name, args);
    }

    void process() {
        static const std::string kOpen = "<|channel>";
        static const std::string kClose = "<channel|>";
        static const std::string kToolOpen = "<|tool_call>";
        static const std::string kToolClose = "<tool_call|>";
        static const std::string kToolResp = "<|tool_response>";
        static const std::string kToolRespClose = "<tool_response|>";
        for (;;) {
            if (state_ == Done) { buf_.clear(); return; }
            if (state_ == Start) {
                if (buf_.empty()) return;
                size_t nw = 0;
                while (nw < buf_.size() &&
                       (buf_[nw] == ' ' || buf_[nw] == '\t' || buf_[nw] == '\r' || buf_[nw] == '\n')) {
                    ++nw;
                }
                if (nw == buf_.size()) return;
                size_t avail = buf_.size() - nw;
                if (avail < kOpen.size() && kOpen.compare(0, avail, buf_, nw, avail) == 0) return;
                if (avail >= kOpen.size() && buf_.compare(nw, kOpen.size(), kOpen) == 0) {
                    buf_.erase(0, nw + kOpen.size());
                    state_ = Header;
                    continue;
                }
                state_ = Content;
                continue;
            }
            if (state_ == Header) {
                size_t nl = buf_.find('\n');
                if (nl == npos) return;
                std::string name = trim_copy(buf_.substr(0, nl));
                buf_.erase(0, nl + 1);
                state_ = (name == "thought") ? Reasoning : Content;
                continue;
            }
            if (state_ == Reasoning) {
                size_t best = npos;
                int which = 0;
                auto check = [&](const std::string& m, int w) {
                    size_t p = buf_.find(m);
                    if (p != npos && p < best) { best = p; which = w; }
                };
                check(kClose, 1);
                check(kToolOpen, 2);
                check(kToolResp, 3);
                if (best != npos) {
                    if (best > 0) emit_reasoning(buf_.substr(0, best));
                    const std::string& m = which == 1 ? kClose : (which == 2 ? kToolOpen : kToolResp);
                    buf_.erase(0, best + m.size());
                    if (which == 1) state_ = Content;
                    else if (which == 2) state_ = ToolCall;
                    else state_ = Done;
                    continue;
                }
                size_t keep = std::max({kClose.size(), kToolOpen.size(), kToolResp.size()}) - 1;
                if (buf_.size() > keep) {
                    size_t n = utf8_safe_prefix_len(buf_, buf_.size() - keep);
                    if (n > 0) {
                        emit_reasoning(buf_.substr(0, n));
                        buf_.erase(0, n);
                    }
                }
                return;
            }
            if (state_ == Content) {
                size_t best = npos;
                int which = 0;
                auto check = [&](const std::string& m, int w) {
                    size_t p = buf_.find(m);
                    if (p != npos && p < best) { best = p; which = w; }
                };
                check(kToolOpen, 1);
                check(kToolResp, 2);
                check(kToolRespClose, 2);
                if (best != npos) {
                    if (best > 0) emit_content(buf_.substr(0, best));
                    const std::string& m = which == 1 ? kToolOpen
                                                      : (buf_.compare(best, kToolResp.size(), kToolResp) == 0
                                                             ? kToolResp : kToolRespClose);
                    buf_.erase(0, best + m.size());
                    if (which == 1) state_ = ToolCall;
                    else state_ = Done;
                    continue;
                }
                size_t keep = std::max({kToolOpen.size(), kToolResp.size(), kToolRespClose.size()}) - 1;
                if (buf_.size() > keep) {
                    size_t n = utf8_safe_prefix_len(buf_, buf_.size() - keep);
                    if (n > 0) {
                        emit_content(buf_.substr(0, n));
                        buf_.erase(0, n);
                    }
                }
                return;
            }
            if (state_ == ToolCall) {
                // Scan quote/Gemma-string-aware so markers inside string literals do not truncate.
                bool in_json_str = false;
                bool json_esc = false;
                bool in_gemma_str = false;
                size_t pos = npos;
                bool use_close = false;
                for (size_t i = 0; i < buf_.size(); ) {
                    if (in_gemma_str) {
                        if (buf_.compare(i, 5, "<|\"|>") == 0) {
                            in_gemma_str = false;
                            i += 5;
                            continue;
                        }
                        ++i;
                        continue;
                    }
                    if (in_json_str) {
                        if (json_esc) { json_esc = false; ++i; continue; }
                        if (buf_[i] == '\\') { json_esc = true; ++i; continue; }
                        if (buf_[i] == '"') in_json_str = false;
                        ++i;
                        continue;
                    }
                    if (buf_.compare(i, kToolClose.size(), kToolClose) == 0) {
                        pos = i; use_close = true; break;
                    }
                    if (buf_.compare(i, kToolResp.size(), kToolResp) == 0) {
                        pos = i; use_close = false; break;
                    }
                    if (buf_.compare(i, 5, "<|\"|>") == 0) {
                        in_gemma_str = true;
                        i += 5;
                        continue;
                    }
                    if (buf_[i] == '"') {
                        in_json_str = true;
                        ++i;
                        continue;
                    }
                    ++i;
                }
                if (pos != npos) {
                    std::string body = buf_.substr(0, pos);
                    size_t consumed = pos + (use_close ? kToolClose.size() : kToolResp.size());
                    buf_.erase(0, consumed);
                    std::string name, args;
                    if (parse_tool_call_body(body, name, args)) {
                        emit_tool(name, args);
                    } else {
                        had_invalid_ = true;
                        if (!body.empty()) emit_content(body);
                    }
                    state_ = use_close ? Content : Done;
                    continue;
                }
                return;
            }
        }
    }
};

// OpenAI stop string/array filter for streamed or accumulated text.
class StopFilter {
public:
    explicit StopFilter(std::vector<std::string> stops) {
        for (auto& s : stops) {
            if (s.empty()) continue;
            if (s.size() > maxlen_) maxlen_ = s.size();
            stops_.push_back(std::move(s));
        }
    }

    std::string feed(const std::string& frag) {
        if (hit_ || frag.empty()) return "";
        buf_ += frag;
        if (stops_.empty()) {
            std::string out;
            out.swap(buf_);
            return out;
        }
        size_t best = std::string::npos;
        for (const auto& s : stops_) {
            size_t p = buf_.find(s);
            if (p != std::string::npos && (best == std::string::npos || p < best)) best = p;
        }
        if (best != std::string::npos) {
            std::string out = buf_.substr(0, best);
            buf_.clear();
            hit_ = true;
            return out;
        }
        size_t keep = maxlen_ > 1 ? maxlen_ - 1 : 0;
        if (keep == 0) {
            std::string out;
            out.swap(buf_);
            return out;
        }
        if (buf_.size() > keep) {
            size_t n = utf8_safe_prefix_len(buf_, buf_.size() - keep);
            if (n == 0) return "";
            std::string out = buf_.substr(0, n);
            buf_.erase(0, n);
            return out;
        }
        return "";
    }

    std::string flush() {
        std::string out;
        if (hit_) {
            buf_.clear();
            return out;
        }
        out.swap(buf_);
        return out;
    }

    bool hit() const { return hit_; }

private:
    std::vector<std::string> stops_;
    size_t maxlen_ = 0;
    std::string buf_;
    bool hit_ = false;
};

static bool env_on_greedy(const char* name) {
    const char* e = std::getenv(name);
    return e && e[0] != '\0' && e[0] != '0';
}

// out_val (optional) receives the resolved/clamped value even when the env var
// is set to an invalid string (which falls back to the default 4, as warned).
static int parse_dflash_spec_nmax(int block_size, int max_t, int* out_val = nullptr) {
    int nmax = 4;
    if (const char* e = std::getenv("IRIS_DFLASH_SPEC_NMAX")) {
        if (e[0] != '\0') {
            errno = 0;
            char* end = nullptr;
            long long v = std::strtoll(e, &end, 10);
            if (std::isspace((unsigned char)e[0]) || errno != 0 || end == e || *end != '\0' || v < INT_MIN || v > INT_MAX) {
                std::fprintf(stderr, "WARN: IRIS_DFLASH_SPEC_NMAX='%s' invalid; using default 4\n", e);
            } else {
                nmax = (int)v;
            }
        }
    }
    int cap = std::min(block_size - 1, std::max(0, max_t - 1));
    if (nmax < 0) nmax = 0;
    if (nmax > cap) nmax = cap;
    if (out_val) *out_val = nmax;
    return nmax;
}

// ---------------------------------------------------------------------------
// Opt-in continuous micro-batched decode (IRIS_SERVE_MICROBATCH=1).
// B<=4 concurrent requests share one weight-read pass per decode step through
// Model::forward(batch_rows) (per-row tokens/positions, per-slot KV via
// push-constant offsets). Prefill runs per request into its KV slot; decode
// steps run all active slots together. Prefix reuse and DFlash are disabled.
// ---------------------------------------------------------------------------
struct MbJob {
    std::vector<int> ids;
    int max_tokens = 0;
    SampleParams sp;
    std::function<void(const std::string&)> on_fragment;
    std::atomic<bool>* cancel = nullptr; // optional caller-body cancel (OpenAI stop)
    GenResult gr;
    std::chrono::steady_clock::time_point t_enter;
    std::chrono::steady_clock::time_point t_prefill_start;
    std::chrono::steady_clock::time_point t_gen0;

    // Worker-owned generation state.
    int slot = -1;
    int cur_pos = 0;
    int id_last = 0;
    int emitted = 0;
    bool stopped = false;
    bool greedy_gpu = false;
    std::vector<int32_t> recent;
    std::unique_ptr<Sampler> smp;
    Utf8StreamBuffer utf8_buf;

    // Completion hand-off to the request thread.
    std::mutex mtx;
    std::condition_variable cv;
    bool done = false;
    std::exception_ptr err;
};
using MbJobPtr = std::shared_ptr<MbJob>;

class MicroBatcher {
public:
    MicroBatcher(VkCtx* ctx_, Model* model_, Tokenizer* tok_, ServerState* st_, int max_batch_, int coalesce_ms_)
        : ctx(ctx_), model(model_), tok(tok_), st(st_), max_batch(max_batch_), coalesce_ms(coalesce_ms_) {
        for (int i = 0; i < 4; ++i) slots[i].reset();
    }
    ~MicroBatcher() { stop_and_join(); }

    void start() { worker = std::thread([this]() { worker_loop(); }); }

    void stop_and_join() {
        {
            std::lock_guard<std::mutex> lk(q_mtx);
            stop_flag = true;
        }
        q_cv.notify_all();
        if (worker.joinable()) worker.join();
    }

    MbJobPtr submit(std::vector<int> ids, int max_tokens, SampleParams sp,
                    std::function<void(const std::string&)> on_fragment,
                    std::atomic<bool>* cancel = nullptr) {
        auto j = std::make_shared<MbJob>();
        j->ids = std::move(ids);
        j->max_tokens = max_tokens;
        j->sp = sp;
        j->on_fragment = std::move(on_fragment);
        j->cancel = cancel;
        j->t_enter = Clock::now();
        j->t_prefill_start = j->t_enter;
        j->t_gen0 = j->t_enter;
        j->gr.finish_reason = "length";
        {
            std::lock_guard<std::mutex> lk(q_mtx);
            if (stop_flag || g_stop) {
                j->gr.finish_reason = "stop";
                std::lock_guard<std::mutex> lk2(j->mtx);
                j->done = true;
                j->cv.notify_all();
                return j;
            }
            const size_t max_pending = (size_t)std::max(1, max_batch) * 16u;
            if (pending.size() >= max_pending)
                throw std::runtime_error("server busy: micro-batch queue full");
            pending.push_back(j);
        }
        q_cv.notify_one();
        return j;
    }

    static void wait_job(const MbJobPtr& j) {
        std::unique_lock<std::mutex> lk(j->mtx);
        j->cv.wait(lk, [&]() { return j->done; });
        if (j->err) std::rethrow_exception(j->err);
    }

private:
    using Clock = std::chrono::steady_clock;
    static double ms_between(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }

    VkCtx* ctx = nullptr;
    Model* model = nullptr;
    Tokenizer* tok = nullptr;
    ServerState* st = nullptr;
    int max_batch = 1;
    int coalesce_ms = 10;
    MbJobPtr slots[4];
    std::deque<MbJobPtr> pending;
    std::mutex q_mtx;
    std::condition_variable q_cv;
    std::atomic<bool> stop_flag{false};
    std::thread worker;

    void emit_token(const MbJobPtr& j, int32_t ntok) {
        if (j->cancel && j->cancel->load()) {
            j->gr.finish_reason = "stop";
            j->stopped = true;
            return;
        }
        j->emitted += 1;
        j->recent.push_back(ntok);
        // Stop tokens terminate the turn cleanly: never decode or emit their
        // text (<turn|>, <eos>) into the response content.
        if (is_eos_token(st->eos_ids, ntok)) {
            j->gr.finish_reason = "stop";
            j->stopped = true;
            return;
        }
        std::string frag = j->utf8_buf.push(tok->decode(std::vector<int32_t>{ntok}));
        if (j->on_fragment && !frag.empty()) j->on_fragment(frag);
        if (j->cancel && j->cancel->load()) {
            j->gr.finish_reason = "stop";
            j->stopped = true;
        }
    }

    void finish_job(MbJobPtr j) noexcept {
        if (j->on_fragment) {
            try {
                std::string utail = j->utf8_buf.flush();
                if (!utail.empty()) j->on_fragment(utail);
            } catch (...) {
                if (!j->err) j->err = std::current_exception();
            }
        }
        auto now = Clock::now();
        j->gr.prompt_tokens = (int)j->ids.size();
        j->gr.cached_tokens = 0;
        j->gr.computed_tokens = (int)j->ids.size();
        j->gr.completion_tokens = j->emitted;
        j->gr.queue_ms = ms_between(j->t_enter, j->t_prefill_start);
        j->gr.prefill_ms = ms_between(j->t_prefill_start, j->t_gen0);
        j->gr.decode_ms = ms_between(j->t_gen0, now);
        j->gr.total_ms = ms_between(j->t_enter, now);
        if (j->slot >= 0 && j->slot < max_batch && slots[j->slot].get() == j.get())
            slots[j->slot].reset();
        j->slot = -1;
        {
            std::lock_guard<std::mutex> lk(j->mtx);
            j->done = true;
        }
        j->cv.notify_all();
    }

    void prefill_job(const MbJobPtr& j, int slot) {
        j->t_prefill_start = Clock::now();
        Cmd cmd(*ctx);
        const int P = (int)j->ids.size();
        int lastT = 0;
        for (int pos = 0; pos < P;) {
            int T = std::min<int>((int)model->MAX_T, P - pos);
            int tail_rows = (pos + T < P) ? 0 : 1;
            model->forward(j->ids.data() + pos, T, pos, cmd, false, false, false, slot, nullptr, nullptr, tail_rows, P);
            lastT = T;
            pos += T;
        }
        const bool greedy_gpu = env_on_greedy("IRIS_GREEDY_GPU_ARGMAX")
            && j->sp.temp <= 0.0f && j->sp.repeat_penalty == 1.0f
            && model->p_argmax.pipe != VK_NULL_HANDLE;
        j->greedy_gpu = greedy_gpu;
        Model::ArgmaxRow gpu_row{};
        std::vector<float> logits;
        if (greedy_gpu) gpu_row = model->argmax_rows_from(cmd, model->b_y, lastT - 1, 1, true)[0];
        else logits = model->lm_head_rows(cmd, lastT - 1, 1);
        cmd.submit_wait();
        j->t_gen0 = Clock::now();
        j->smp = std::make_unique<Sampler>(j->sp);
        j->recent.assign(j->ids.begin(), j->ids.end());
        int32_t ntok = greedy_gpu ? gpu_row.id : j->smp->sample(logits.data(), model->cfg.vocab, j->recent);
        j->cur_pos = P;
        j->id_last = ntok;
        emit_token(j, ntok);
        if (j->stopped || j->emitted >= j->max_tokens) finish_job(j);
    }

    void decode_step() {
        std::vector<MbJobPtr> act;
        for (int s = 0; s < 4; ++s) {
            if (!slots[s] || slots[s]->stopped) continue;
            if (slots[s]->cancel && slots[s]->cancel->load()) {
                slots[s]->gr.finish_reason = "stop";
                slots[s]->stopped = true;
                finish_job(slots[s]);
                continue;
            }
            if (slots[s]->emitted < slots[s]->max_tokens)
                act.push_back(slots[s]);
        }
        if (act.empty()) return;
        const int B = (int)act.size();
        int toks[4] = {0, 0, 0, 0};
        int poss[4] = {0, 0, 0, 0};
        int sids[4] = {0, 0, 0, 0};
        bool all_gpu_argmax = true;
        for (int i = 0; i < B; ++i) {
            toks[i] = act[i]->id_last;
            poss[i] = act[i]->cur_pos;
            sids[i] = act[i]->slot;
            if (!act[i]->greedy_gpu) all_gpu_argmax = false;
        }
        Cmd cmd(*ctx);
        model->forward(toks, B, 0, cmd, false, false, false, 0, poss, sids);
        Model::ArgmaxRow rows[4];
        std::vector<float> logits;
        if (all_gpu_argmax) {
            auto ar = model->argmax_rows_from(cmd, model->b_y, 0, B, true);
            for (int i = 0; i < B; ++i) rows[i] = ar[(size_t)i];
        } else {
            logits = model->lm_head_rows_from(cmd, model->b_y, 0, B, true);
        }
        cmd.submit_wait();
        {
            std::lock_guard<std::mutex> lk(st->gen_mutex);
            st->mb_batches += 1;
            if ((uint64_t)B > st->mb_max_batch_seen) st->mb_max_batch_seen = (uint64_t)B;
        }
        const int vocab = model->cfg.vocab;
        for (int i = 0; i < B; ++i) {
            const MbJobPtr& j = act[i];
            int32_t ntok = 0;
            if (j->greedy_gpu) {
                if (all_gpu_argmax) {
                    ntok = rows[i].id;
                } else {
                    const float* row = logits.data() + (size_t)i * (size_t)vocab;
                    int best = 0;
                    float bv = row[0];
                    for (int v = 1; v < vocab; ++v) if (row[v] > bv) { bv = row[v]; best = v; }
                    ntok = best;
                }
            } else {
                const float* row = logits.data() + (size_t)i * (size_t)vocab;
                ntok = j->smp->sample(row, vocab, j->recent);
            }
            j->cur_pos += 1;
            j->id_last = ntok;
            emit_token(j, ntok);
            if (j->stopped || j->emitted >= j->max_tokens) finish_job(j);
        }
    }

    void abort_all(std::vector<MbJobPtr>* extra = nullptr) noexcept {
        for (int s = 0; s < 4; ++s) {
            if (slots[s]) {
                slots[s]->stopped = true;
                slots[s]->gr.finish_reason = "stop";
                finish_job(slots[s]);
            }
        }
        if (extra) {
            for (auto& j : *extra) {
                if (!j || j->done) continue;
                j->stopped = true;
                j->gr.finish_reason = "stop";
                finish_job(j);
            }
            extra->clear();
        }
        std::deque<MbJobPtr> dropped;
        {
            std::lock_guard<std::mutex> lk(q_mtx);
            dropped.swap(pending);
        }
        for (auto& j : dropped) {
            j->gr.finish_reason = "stop";
            j->gr.prompt_tokens = (int)j->ids.size();
            j->gr.computed_tokens = (int)j->ids.size();
            j->gr.queue_ms = ms_between(j->t_enter, Clock::now());
            j->gr.total_ms = j->gr.queue_ms;
            {
                std::lock_guard<std::mutex> lk2(j->mtx);
                j->done = true;
            }
            j->cv.notify_all();
        }
    }

    void worker_loop() {
        while (true) {
            std::vector<MbJobPtr> incoming;
            {
                std::unique_lock<std::mutex> lk(q_mtx);
                bool any_slot = false;
                for (int s = 0; s < max_batch; ++s) if (slots[s]) any_slot = true;
                if (!any_slot && pending.empty()) {
                    while (pending.empty() && !stop_flag && !g_stop) q_cv.wait(lk);
                }
                if (stop_flag || g_stop) {
                    lk.unlock();
                    abort_all();
                    break;
                }
                if (!any_slot && !pending.empty()) {
                    // Coalesce a short window when idle so concurrent B requests
                    // enter the same micro-batch even if their HTTP arrivals straddle.
                    if (max_batch > 1 && !stop_flag && !g_stop) {
                        auto deadline = Clock::now() + std::chrono::milliseconds(coalesce_ms);
                        while (!stop_flag && !g_stop && pending.size() < (size_t)max_batch) {
                            if (q_cv.wait_until(lk, deadline) == std::cv_status::timeout) break;
                        }
                    }
                }
                if (stop_flag || g_stop) {
                    lk.unlock();
                    abort_all();
                    break;
                }
                int free_slots = 0;
                for (int s = 0; s < max_batch; ++s) if (!slots[s]) ++free_slots;
                while (!pending.empty() && (int)incoming.size() < free_slots) {
                    incoming.push_back(pending.front());
                    pending.pop_front();
                }
            }
            if (stop_flag || g_stop) { abort_all(&incoming); break; }
            for (size_t ii = 0; ii < incoming.size(); ++ii) {
                MbJobPtr j = std::move(incoming[ii]);
                if (!j) continue;
                if (j->cancel && j->cancel->load()) {
                    j->stopped = true;
                    j->gr.finish_reason = "stop";
                    finish_job(j);
                    continue;
                }
                int slot = -1;
                for (int s = 0; s < max_batch; ++s) if (!slots[s]) { slot = s; break; }
                if (slot < 0) {
                    std::lock_guard<std::mutex> lk(q_mtx);
                    pending.push_front(j);
                    for (size_t k = incoming.size(); k-- > ii + 1; ) {
                        if (incoming[k]) pending.push_front(std::move(incoming[k]));
                    }
                    incoming.clear();
                    break;
                }
                j->slot = slot;
                slots[slot] = j;
                try {
                    prefill_job(j, slot);
                } catch (...) {
                    j->err = std::current_exception();
                    finish_job(j);
                }
                if (stop_flag || g_stop) break;
            }
            if (stop_flag || g_stop) { abort_all(&incoming); break; }
            bool any_active = false;
            for (int s = 0; s < 4; ++s) if (slots[s]) any_active = true;
            if (any_active) {
                try {
                    decode_step();
                } catch (...) {
                    std::exception_ptr ep = std::current_exception();
                    for (int s = 0; s < 4; ++s) {
                        if (slots[s]) {
                            slots[s]->err = ep;
                            finish_job(slots[s]);
                        }
                    }
                }
            }
        }
    }
};

// Micro-batched request entry: enqueue + wait on the batch worker, then update
// the shared serve counters and emit the same SERVE_REQ line as the base path.
void run_generation_mb(ServerState& st, const std::vector<int>& ids, int max_tokens,
                       const SampleParams& sp, const std::function<void(const std::string&)>& on_fragment,
                       GenResult& gr, std::atomic<bool>* cancel = nullptr) {
    std::shared_ptr<MicroBatcher> b;
    {
        std::lock_guard<std::mutex> blk(st.batcher_mtx);
        b = st.batcher;
    }
    if (!b) throw std::runtime_error("micro-batch worker unavailable");
    MbJobPtr j = b->submit(ids, max_tokens, sp, on_fragment, cancel);
    MicroBatcher::wait_job(j);
    gr = j->gr;
    {
        std::lock_guard<std::mutex> lock(st.gen_mutex);
        if (gr.cached_tokens > 0) ++st.prefix_kv_hits;
        else ++st.prefix_kv_misses;
        ++st.requests;
        ++st.chat_requests;
        std::fprintf(stderr,
                     "SERVE_REQ n=%llu prompt_tokens=%d cached_tokens=%d computed_tokens=%d "
                     "prev_valid=0 reuse_pos=0 divergence=0 draft_kv_reset=0 exact_hit=0 "
                     "fuzzy_hit=0 fuzzy_saved_tok=0 fuzzy_delta=0 "
                     "completion_tokens=%d prefill_ms=%.3f decode_ms=%.3f total_ms=%.3f mb_batch=%d\n",
                     (unsigned long long)st.requests, gr.prompt_tokens, gr.cached_tokens, gr.computed_tokens,
                     gr.completion_tokens, gr.prefill_ms, gr.decode_ms, gr.total_ms, st.microbatch_max);
        std::fflush(stderr);
    }
}

// Runs one chat completion under the generation mutex. Prefix-KV reuse is active
// (Model::prefix_reuse_enabled), and on_fragment receives incremental decoded text.
void run_generation(ServerState& st, const std::vector<int>& ids, int max_tokens,
                    const SampleParams& sp, const std::function<void(const std::string&)>& on_fragment,
                    GenResult& gr, std::atomic<bool>* cancel = nullptr,
                    JsonGrammarGuard* grammar = nullptr) {
    if (st.microbatch_enabled) {
        // Never bypass MicroBatcher under gen_mutex (worker touches shared KV/buffers).
        run_generation_mb(st, ids, max_tokens, sp, on_fragment, gr, cancel);
        return;
    }
    const bool use_grammar = (grammar && grammar->enabled());
    Model& model = *st.model;
    const int P = (int)ids.size();
    auto t_enter = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(st.gen_mutex);
    auto t_lock = std::chrono::steady_clock::now();
    gr.queue_ms = std::chrono::duration<double, std::milli>(t_lock - t_enter).count();

    // Phase6-A core / Wave13-C multi-slot LRU prefix-KV pool. Legacy slots=1
    // path uses Model::prefix_reuse_plan exactly as before. With
    // IRIS_SERVE_PREFIX_SLOTS=N>1, Model::prefix_pool_plan picks the slot with
    // the longest cached token prefix (or the LRU victim on a miss), resets
    // draft KV on slot switch/divergence, and every forward targets kv_slot.
    const bool pool_mode = (model.prefix_pool_slots > 1);
    Model::PrefixSlotPlan pool_plan{};
    Model::PrefixReusePlan plan;
    int kv_slot = 0;
    if (pool_mode) {
        pool_plan = model.prefix_pool_plan(ids);
        kv_slot = pool_plan.slot;
        plan.reuse_pos = pool_plan.reuse_pos;
        plan.prev_valid = pool_plan.prev_valid;
        plan.divergence = pool_plan.divergence;
        plan.exact_hit = pool_plan.exact_hit;
        plan.draft_kv_reset = pool_plan.draft_kv_reset;
        plan.fuzzy_hit = pool_plan.fuzzy_hit;
        plan.fuzzy_r_end = pool_plan.fuzzy_r_end;
        plan.fuzzy_s_end = pool_plan.fuzzy_s_end;
        plan.fuzzy_delta = pool_plan.fuzzy_delta;
        plan.fuzzy_saved_tok = pool_plan.fuzzy_saved_tok;
        plan.fuzzy_skip_draft_shift = pool_plan.fuzzy_skip_draft_shift;
    } else {
        plan = model.prefix_reuse_plan(ids);
    }
    const int reuse_pos = std::min(plan.reuse_pos, P);
    int compute_from = reuse_pos;
    if (compute_from >= P) {
        // Exact-hit: all prompt KV is cached, but logits of the last prompt token
        // are not retained. Recompute that single token (KV is overwritten with the
        // identical value) to obtain b_y / logits for generation.
        compute_from = P - 1;
    }
    if (compute_from < 0) compute_from = 0;
    gr.prompt_tokens = P;
    if (plan.fuzzy_hit) {
        gr.cached_tokens = std::max(0, std::min(P - 1, plan.reuse_pos + plan.fuzzy_saved_tok));
        gr.computed_tokens = P - gr.cached_tokens;
    } else {
        gr.cached_tokens = compute_from; // prompt tokens whose KV came from the prefix cache
        gr.computed_tokens = P - compute_from;
    }

    auto t_pre0 = std::chrono::steady_clock::now();
    Cmd cmd(*st.ctx);
    // Opt-in IRIS_SERVE_DFLASH=1: DFlash speculative decode. Per-request guard:
    // without IRIS_DFLASH_SAMPLED=1 only greedy requests (sp.temp <= 0 &&
    // sp.repeat_penalty == 1) take the spec path; sampled requests (temp>0 /
    // default temp=0.6) fall back cleanly to the base decode loop.
    // With opt-in IRIS_DFLASH_SAMPLED=1 (default OFF), temp>0 requests run the
    // exact Leviathan/Chen rejection-sampled spec path (still requires
    // repeat_penalty == 1 since the draft/verify dists must be unpenalized).
    const bool sampled_dflash = env_on_greedy("IRIS_DFLASH_SAMPLED");
    const bool spec_req = env_on_greedy("IRIS_SERVE_DFLASH")
        && model.draft
        && (sampled_dflash
                ? (sp.repeat_penalty == 1.0f)
                : (sp.temp <= 0.0f && sp.repeat_penalty == 1.0f))
        && env_on_greedy("IRIS_DFLASH_SPEC") && !env_on_greedy("IRIS_NO_DFLASH_SPEC");
    // IRIS_GREEDY_GPU_ARGMAX=1 (default OFF): zero-logit-readback greedy decode.
    // argmax_rows_from keeps logits on the GPU and runs argmax_rows.comp
    // (first-index strict-< ties, matching the host scan). Non-greedy requests
    // (temp>0 or repeat_penalty!=1) keep the host Sampler path byte-identical.
    const bool greedy_gpu = (env_on_greedy("IRIS_GREEDY_GPU_ARGMAX") || spec_req)
        && !use_grammar
        && sp.temp <= 0.0f && sp.repeat_penalty == 1.0f
        && model.p_argmax.pipe != VK_NULL_HANDLE;
    if (env_on_greedy("IRIS_GREEDY_GPU_ARGMAX") && greedy_gpu)
        std::fprintf(stderr, "GREEDY_GPU_ARGMAX=1 active\n");
    int lastT = 0;
    Model::ArgmaxRow gpu_row{};
    std::vector<float> logits;
    try {
        lastT = model.prefill_with_plan(ids, plan, cmd, kv_slot);
        if (greedy_gpu) gpu_row = model.argmax_rows_from(cmd, model.b_y, lastT - 1, 1, true)[0];
        else logits = model.lm_head_rows(cmd, lastT - 1, 1);
    } catch (...) {
        // Invalidate prefix metadata committed during recording if prefill threw before submit.
        if (model.prefix_reuse_enabled) {
            if (model.prefix_pool_slots > 1 && kv_slot >= 0 &&
                kv_slot < (int)model.prefix_slots_meta.size()) {
                model.prefix_slots_meta[(size_t)kv_slot].tokens.clear();
            } else {
                model.kv_token_history.clear();
            }
        }
        throw;
    }
    auto t_pre1 = std::chrono::steady_clock::now();
    gr.prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

    Sampler smp(sp);
    std::vector<int32_t> out_ids;
    std::vector<int32_t> recent(ids.begin(), ids.end());
    int cur_pos = P;
    gr.finish_reason = "length";
    auto t_gen0 = t_pre1;
    auto host_argmax = [&](const float* row) -> int32_t {
        int best = 0;
        float bv = row[0];
        for (int v = 1; v < model.cfg.vocab; ++v) if (row[v] > bv) { bv = row[v]; best = v; }
        return best;
    };
    // Same first-index strict-'>' argmax scan, also returning the greedy logit
    // margin top1 - top2 (0 on an exact tie). Used only by the opt-in adaptive
    // greedy DFlash gate so argmax_rows/GPU fast_cycle paths stay untouched.
    auto host_argmax_margin = [&](const float* row, float* margin_out) -> int32_t {
        int best = 0;
        float max1 = row[0];
        float max2 = -std::numeric_limits<float>::infinity();
        for (int v = 1; v < model.cfg.vocab; ++v) {
            const float x = row[v];
            if (x > max1) { max2 = max1; max1 = x; best = v; }
            else if (x > max2) { max2 = x; }
        }
        if (margin_out) {
            const float m = max1 - max2;
            *margin_out = std::isfinite(m) && m > 0.0f ? m : 0.0f;
        }
        return best;
    };
    bool stopped = false;
    Utf8StreamBuffer utf8_buf;
    auto cancelled = [&]() { return cancel && cancel->load(); };
    auto emit_tok = [&](int32_t ntok) {
        out_ids.push_back(ntok);
        recent.push_back(ntok);
        // Stop tokens terminate the turn cleanly: never decode or emit their
        // text (<turn|>, <eos>) into the response content.
        if (is_eos_token(st.eos_ids, ntok)) {
            gr.finish_reason = "stop";
            stopped = true;
            return;
        }
        std::string frag = utf8_buf.push(st.tok->decode(std::vector<int32_t>{ntok}));
        if (on_fragment && !frag.empty()) on_fragment(frag);
        if (cancelled()) {
            gr.finish_reason = "stop";
            stopped = true;
        }
    };

    std::vector<uint32_t> gram_bits;
    auto maybe_mask = [&](float* row, const JsonGrammarGuard* g) {
        if (g && g->enabled()) g->apply_mask(row, model.cfg.vocab, gram_bits);
    };
    if (spec_req) {
        gr.dflash_enabled = true;
        // IRIS_DFLASH_ADAPTIVE_NMAX=1 (default OFF): confidence-gated dynamic
        // speculative length m in {0, 1..7} from draft-side q_max (sampled) /
        // logit margin (greedy) plus a rolling 8-cycle EMA pre-lm_head cap
        // nmax_ema in {2, 4, 7}. When OFF nothing below allocates or runs and
        // every legacy path is byte-for-byte unchanged.
        const bool adaptive_nmax = env_on_greedy("IRIS_DFLASH_ADAPTIVE_NMAX");
        iris_dflash_adaptive::ConfThresholds conf_th{};
        iris_dflash_adaptive::ConfThresholds greedy_conf_th{};
        if (adaptive_nmax) {
            if (const char* e = std::getenv("IRIS_DFLASH_CONF_MIN")) {
                if (!iris_dflash_adaptive::parse_conf_thresholds(e, conf_th)) {
                    std::fprintf(stderr,
                                 "WARN: IRIS_DFLASH_CONF_MIN='%s' invalid "
                                 "(want theta_step,theta_chain,theta_bail in (0,1]); "
                                 "using defaults 0.20,0.08,0.12\n", e);
                    std::fflush(stderr);
                    conf_th = iris_dflash_adaptive::ConfThresholds{};
                }
            }
            greedy_conf_th = conf_th;
            if (const char* eg = std::getenv("IRIS_DFLASH_GREEDY_CONF_MIN")) {
                if (eg[0] != '\0' && !iris_dflash_adaptive::parse_conf_thresholds(eg, greedy_conf_th)) {
                    std::fprintf(stderr,
                                 "WARN: IRIS_DFLASH_GREEDY_CONF_MIN='%s' invalid "
                                 "(want theta_step,theta_chain,theta_bail in (0,1]); "
                                 "falling back to IRIS_DFLASH_CONF_MIN (%.2f,%.2f,%.2f)\n",
                                 eg, conf_th.theta_step, conf_th.theta_chain, conf_th.theta_bail);
                    std::fflush(stderr);
                    greedy_conf_th = conf_th;
                }
            }
        }
        if (sp.temp > 0.0f) {
        // ---- Wave14-A: lossless Leviathan/Chen rejection-sampled DFlash ----
        // Target p_i and draft q_i are the same truncated softmax family
        // (temp/top_k/top_p/min_p from the request) over their own logits rows,
        // each summing to 1. Sample d_i ~ q_i, accept with min(1, p_i(d)/q_i(d));
        // on the first rejection emit from normalize(max(0, p_i - q_i)); if all
        // m drafts accept, emit the bonus from p_m. Token-by-token this samples
        // exactly the target distribution, so outputs are lossless vs the base
        // decode loop. Only the accepted prefix (Tacc) is injected and
        // prefix_commit'ed so rejected-suffix KV never enters kv_token_history.
        // With IRIS_SERVE_JSON_GRAMMAR=1, draft q_i and target p_i are dual-masked
        // at identical optimistic snapshots S[i], with Tacc rollback on reject
        // and cross-boundary truncation at <channel|>.
        gr.spec_sampled = true;
        std::fprintf(stderr, "DFLASH_SAMPLED=1 active (temp=%.3f)\n", sp.temp);
        const int V = model.cfg.vocab;
        // First token: exact base-path sampling from the prefill logits row.
        if (use_grammar) maybe_mask(logits.data(), grammar);
        int32_t id_last = smp.sample(logits.data(), V, recent);
        if (use_grammar) grammar->accept(id_last);
        emit_tok(id_last);
        if (g_stop) { gr.finish_reason = "stop"; stopped = true; }

        int spec_nmax_val = 4;
        int nmax = parse_dflash_spec_nmax((int)model.draft->block_size, (int)model.MAX_T, &spec_nmax_val);
        const int block_T = (int)model.draft->block_size;
        const int block_cap = std::min(block_T - 1, std::max(0, (int)model.MAX_T - 1));
        const char* spec_nmax_env = std::getenv("IRIS_DFLASH_SPEC_NMAX");
        const bool spec_nmax_set = spec_nmax_env && spec_nmax_env[0] != '\0';
        // Adaptive ceiling: an explicit IRIS_DFLASH_SPEC_NMAX caps nmax_ema when
        // set; otherwise the adaptive ceiling is the full block cap (block_T-1,
        // MAX_T-1). Never exceeds MAX_SEQ - cur_pos - 1 (room clamp below).
        const int nmax_ceiling = adaptive_nmax
            ? (spec_nmax_set ? spec_nmax_val : block_cap)
            : nmax;
        iris_dflash_adaptive::NmaxEma ema_ctrl;
        const bool spec_trace = env_on_greedy("IRIS_DFLASH_SPEC_TRACE");
        int cycles = 0, drafted_total = 0, accepted_total = 0;
        double draft_ms = 0.0, verify_ms = 0.0;

        auto dist_lookup = [](const SampleDist& d, int32_t id) -> float {
            for (size_t i = 0; i < d.ids.size(); ++i)
                if (d.ids[i] == id) return d.p[i];
            return 0.0f;
        };
        // q_max = max probability in the draft's truncated distribution q_r.
        auto dist_qmax = [](const SampleDist& d) -> float {
            float mx = 0.0f;
            for (float pv : d.p) if (pv > mx) mx = pv;
            return mx;
        };
        // Opt-in IRIS_GPU_SPEC_SAMPLE=1 (default OFF, fail-closed).
        const bool use_gpu_spec = model.gpu_spec_eligible(sp.top_k, sp.repeat_penalty)
            && std::isfinite(sp.temp) && sp.temp > 0.0f && model.dump_dir.empty()
            && nmax_ceiling <= 15 && (uint32_t)(nmax_ceiling + 1) <= model.spec_rows
            && (2 * nmax_ceiling + 3) <= 64;
        const uint32_t spec_mask_words = (uint32_t)((V + 31) / 32);
        auto build_gpu_mask = [&](const JsonGrammarGuard* g, std::vector<uint32_t>& out) {
            out.assign(spec_mask_words, 0xFFFFFFFFu);
            if (g && g->enabled()) {
                std::vector<uint32_t> tmp;
                if (g->build_allowed_bits(tmp, V) && (int)tmp.size() == (int)spec_mask_words) out.swap(tmp);
            }
        };
        // Residual normalize(max(0, p - q)) over the union support. Ids only in
        // q's support contribute max(0, 0 - q) == 0, so scanning p's support
        // suffices. q==0 is safe: a sampled id always has q>0, and any
        // float-rounding degenerate (empty residual / norm<=0) falls back to
        // sampling p itself.
        auto sample_residual = [&](const SampleDist& pd, const SampleDist& qd) -> int32_t {
            SampleDist rd;
            double norm = 0.0;
            rd.ids.reserve(pd.ids.size());
            rd.p.reserve(pd.p.size());
            if (qd.ids.size() <= 64u) {
                for (size_t i = 0; i < pd.ids.size(); ++i) {
                    float w = pd.p[i] - dist_lookup(qd, pd.ids[i]);
                    if (w > 0.0f) { rd.ids.push_back(pd.ids[i]); rd.p.push_back(w); norm += w; }
                }
            } else {
                std::unordered_map<int32_t, float> qmap;
                qmap.reserve(qd.ids.size() * 2u);
                for (size_t j = 0; j < qd.ids.size(); ++j) qmap[qd.ids[j]] = qd.p[j];
                for (size_t i = 0; i < pd.ids.size(); ++i) {
                    auto it = qmap.find(pd.ids[i]);
                    float qv = (it != qmap.end()) ? it->second : 0.0f;
                    float w = pd.p[i] - qv;
                    if (w > 0.0f) { rd.ids.push_back(pd.ids[i]); rd.p.push_back(w); norm += w; }
                }
            }
            if (rd.ids.empty() || norm <= 0.0) return smp.sample_from(pd);
            for (size_t i = 0; i < rd.p.size(); ++i) rd.p[i] = (float)(rd.p[i] / norm);
            return smp.sample_from(rd);
        };

        while (!stopped && !g_stop && (int)out_ids.size() < max_tokens) {
            // Match the CLI headroom check: keep block_T (8) positions in bounds.
            if (cur_pos + block_T > (int)model.MAX_SEQ) break;
            auto c0 = std::chrono::steady_clock::now();
            int nmax_use = nmax;
            int nmax_ema = 0;
            bool ema_probe = false;
            double ema_at_dec = 0.0;
            int room = (int)model.MAX_SEQ - cur_pos - 1;
            if (adaptive_nmax) {
                // Pre-lm_head rolling 8-cycle EMA cap (nmax_ema in {2,4,7}).
                ema_at_dec = ema_ctrl.ema();
                nmax_ema = ema_ctrl.cap_for_cycle(nmax_ceiling);
                ema_probe = ema_ctrl.probe_this_cycle();
                nmax_use = nmax_ema;
            }
            if (nmax_use > room) nmax_use = room > 0 ? room : 0;
            model.draft_block_forward_nolh(cmd, id_last, block_T, cur_pos, kv_slot);
            std::vector<int32_t> drafts;
            std::vector<SampleDist> qdist;
            std::vector<JsonGrammarGuard> gsnaps;
            std::vector<uint32_t> gpu_mask;
            if (use_grammar) gsnaps.push_back(*grammar);
            // Post-draft-lm_head confidence gate: uses ONLY draft qmax rows and
            // runs BEFORE the target forward; breaks at the first miss (strict
            // draft prefix, target-lossless = same as a smaller nmax).
            bool gate_bail = false;
            float conf0 = 0.0f;
            iris_dflash_adaptive::GateStepper gate(conf_th);
            if (use_gpu_spec) {
                // Deterministic uniform01 draws: nmax_use draft draws + up to
                // nmax_use conditional acceptance draws + 1 bonus/residual draw.
                std::vector<double> ru;
                ru.reserve((size_t)(2 * nmax_use + 3));
                for (int i = 0; i < 2 * nmax_use + 3; ++i) ru.push_back(smp.uniform01());
                model.spec_upload_rng(ru.data(), (int)ru.size());
                if (nmax_use > 0) {
                    // Draft logits rows 0..nmax_use-1 in b_logits, stay on GPU.
                    model.lm_head_chunk(cmd, model.b_draft_out, 1, nmax_use, false, false, false);
                    if (use_grammar) {
                        uint32_t outw[64];
                        for (int r = 0; r < nmax_use; ++r) {
                            build_gpu_mask(&gsnaps.back(), gpu_mask);
                            model.spec_upload_mask(gpu_mask.data(), 1, (int)spec_mask_words);
                            model.spec_row_stats(cmd, 1, r, 0, (int)spec_mask_words, true, false, sp.top_k);
                            model.spec_draft_sample(cmd, 1, sp.top_k, sp.temp, sp.top_p, sp.min_p, r, r);
                            cmd.flush();
                            model.spec_read_out(outw, 48);
                            if (adaptive_nmax) {
                                float qm = 0.0f;
                                std::memcpy(&qm, &outw[r * 3 + 2], 4);
                                if (r == 0) conf0 = qm;
                                if (!gate.step(qm)) { gate_bail = gate.bail(); break; }
                            }
                            int32_t dr = (int32_t)outw[r * 3 + 0];
                            drafts.push_back(dr);
                            JsonGrammarGuard next_g = gsnaps.back();
                            bool closed_thought = next_g.accept(dr);
                            gsnaps.push_back(std::move(next_g));
                            if (closed_thought) break;
                        }
                    } else {
                        model.spec_row_stats(cmd, nmax_use, 0, 0, 1, false, false, sp.top_k);
                        model.spec_draft_sample(cmd, nmax_use, sp.top_k, sp.temp, sp.top_p, sp.min_p, 0, 0);
                        cmd.flush();
                        uint32_t outw[64];
                        model.spec_read_out(outw, 48);
                        for (int r = 0; r < nmax_use; ++r) {
                            if (adaptive_nmax) {
                                float qm = 0.0f;
                                std::memcpy(&qm, &outw[r * 3 + 2], 4);
                                if (r == 0) conf0 = qm;
                                if (!gate.step(qm)) { gate_bail = gate.bail(); break; }
                            }
                            drafts.push_back((int32_t)outw[r * 3 + 0]);
                        }
                    }
                }
            } else if (nmax_use > 0) {
                // Draft rows 1..nmax: q_i dist from draft logits, d_i ~ q_i.
                auto dlog = model.lm_head_rows_from(cmd, model.b_draft_out, 1, nmax_use, false);
                qdist.reserve(nmax_use);
                for (int r = 0; r < nmax_use; ++r) {
                    if (use_grammar) maybe_mask(&dlog[(size_t)r * V], &gsnaps.back());
                    SampleDist qr = smp.dist(&dlog[(size_t)r * V], V, recent);
                    if (adaptive_nmax) {
                        // q_max = max_p(q_r). Hook for Decode R1 merge: feed R1's
                        // spec_out[r*3 + 2] q_max here (identical gating rule;
                        // R1 can early-bail after row 0 when qmax0 < theta_bail).
                        const float qm = dist_qmax(qr);
                        if (r == 0) conf0 = qm;
                        if (!gate.step(qm)) { gate_bail = gate.bail(); break; }
                    }
                    qdist.push_back(std::move(qr));
                    int32_t dr = smp.sample_from(qdist.back());
                    drafts.push_back(dr);
                    if (use_grammar) {
                        JsonGrammarGuard next_g = gsnaps.back();
                        bool closed_thought = next_g.accept(dr);
                        gsnaps.push_back(std::move(next_g));
                        if (closed_thought) break; // verify up to <channel|>; next cycle starts masked
                    }
                }
            }
            auto c1 = std::chrono::steady_clock::now();
            int m = (int)drafts.size();
            std::vector<int> vtoks;
            vtoks.reserve((size_t)m + 1);
            vtoks.push_back(id_last);
            for (int32_t d : drafts) vtoks.push_back(d);
            model.forward(vtoks.data(), m + 1, cur_pos, cmd, false, true, false, kv_slot);
            std::vector<int32_t> accepted_drafts;
            int32_t bonus = -1;
            bool boundary_hit = false;
            if (use_gpu_spec) {
                // Target verify rows 0..m stay on GPU; softcap fused in row_stats.
                model.lm_head_chunk(cmd, model.b_y, 0, m + 1, true, true, /*defer_softcap=*/true);
                if (use_grammar) {
                    const int mask_rows = m + 1;
                    std::vector<uint32_t> all_mask((size_t)mask_rows * (size_t)spec_mask_words);
                    for (int i = 0; i < mask_rows; ++i) {
                        build_gpu_mask(&gsnaps[(size_t)i], gpu_mask);
                        std::memcpy(all_mask.data() + (size_t)i * spec_mask_words,
                                    gpu_mask.data(), (size_t)spec_mask_words * 4ull);
                    }
                    model.spec_upload_mask(all_mask.data(), mask_rows, (int)spec_mask_words);
                    model.spec_row_stats(cmd, mask_rows, 0, 0, (int)spec_mask_words, true, true, sp.top_k);
                } else {
                    model.spec_row_stats(cmd, m + 1, 0, 0, 1, false, true, sp.top_k);
                }
                if (m > 0) model.spec_upload_drafts(drafts.data(), m);
                model.spec_verify_sample(cmd, m, sp.top_k, sp.temp, sp.top_p, sp.min_p, nmax_use);
                cmd.flush();
                uint32_t outw[64];
                model.spec_read_out(outw, 52);
                int gacc = (int)outw[48];
                if (gacc < 0) gacc = 0;
                if (gacc > m) gacc = m;
                bonus = (int32_t)outw[49];
                if (use_grammar) {
                    // Cross-boundary <channel|> detection on tiny draft ids: truncate
                    // commit right at the closing draft and emit it as the bonus.
                    for (int i = 0; i < gacc; ++i) {
                        if (!gsnaps[(size_t)i].is_active() && gsnaps[(size_t)i + 1].is_active()) {
                            gacc = i;
                            bonus = drafts[(size_t)i];
                            boundary_hit = true;
                            break;
                        }
                    }
                }
                accepted_drafts.assign(drafts.begin(), drafts.begin() + gacc);
            } else {
            // Target verify rows 0..m: p_i dist from target logits.
            auto vlog = model.lm_head_rows_from(cmd, model.b_y, 0, m + 1, true, true);
            for (int i = 0; i < m; ++i) {
                if (use_grammar) maybe_mask(&vlog[(size_t)i * V], &gsnaps[(size_t)i]);
                SampleDist pd = smp.dist(&vlog[(size_t)i * V], V, recent);
                int32_t d = drafts[i];
                float p_d = dist_lookup(pd, d);
                float q_d = dist_lookup(qdist[i], d);
                bool accept;
                if (p_d <= 0.0f) {
                    accept = false; // p==0 (q==0 degenerate): reject; residual excludes it
                } else if (p_d >= q_d) {
                    accept = true;  // includes the q_d == 0 guard (never sampled, but safe)
                } else {
                    accept = (smp.uniform01() < (double)p_d / (double)q_d);
                }
                if (accept) {
                    if (use_grammar && !gsnaps[(size_t)i].is_active() && gsnaps[(size_t)i + 1].is_active()) {
                        // Cross-boundary <channel|> inside accepted draft: truncate commit
                        // right at d so post-close tokens are generated dual-masked next cycle.
                        bonus = d;
                        boundary_hit = true;
                        break;
                    }
                    accepted_drafts.push_back(d);
                } else { bonus = sample_residual(pd, qdist[i]); break; }
            }
            if (bonus < 0) {
                // All m accepted: bonus token from p_m (row m).
                if (use_grammar) maybe_mask(&vlog[(size_t)m * V], &gsnaps[(size_t)m]);
                SampleDist pdm = smp.dist(&vlog[(size_t)m * V], V, recent);
                bonus = smp.sample_from(pdm);
            }
            } // end !use_gpu_spec verify
            if (use_grammar) {
                if (boundary_hit) {
                    *grammar = gsnaps[accepted_drafts.size() + 1];
                } else {
                    *grammar = gsnaps[accepted_drafts.size()];
                    grammar->accept(bonus);
                }
            }
            auto c2 = std::chrono::steady_clock::now();
            double cd = std::chrono::duration<double, std::milli>(c1 - c0).count();
            double cv = std::chrono::duration<double, std::milli>(c2 - c1).count();
            draft_ms += cd;
            verify_ms += cv;
            cycles++;
            drafted_total += m;
            accepted_total += (int)accepted_drafts.size();
            if (adaptive_nmax)
                ema_ctrl.note_cycle(nmax_ema, (int)accepted_drafts.size());
            if (spec_trace) {
                if (adaptive_nmax) {
                    std::fprintf(stderr,
                                 "SERVE_SEL_TRACE cycle=%d accepted=%d drafted=%d nmax_use=%d nmax_ema=%d ema=%.3f probe=%d bail=%d conf0=%.3f c_draft_ms=%.3f c_verify_ms=%.3f sampled=1\n",
                                 cycles - 1, (int)accepted_drafts.size(), m, nmax_use, nmax_ema, ema_at_dec,
                                 ema_probe ? 1 : 0, gate_bail ? 1 : 0, conf0, cd, cv);
                } else {
                    std::fprintf(stderr,
                                 "SERVE_SEL_TRACE cycle=%d accepted=%d drafted=%d nmax_use=%d c_draft_ms=%.3f c_verify_ms=%.3f sampled=1\n",
                                 cycles - 1, (int)accepted_drafts.size(), m, nmax_use, cd, cv);
                }
                std::fflush(stderr);
            }
            // Stream each accepted token, then the bonus token.
            for (int32_t tok : accepted_drafts) {
                if (stopped || (int)out_ids.size() >= max_tokens) break;
                emit_tok(tok);
            }
            if (!stopped && (int)out_ids.size() < max_tokens) emit_tok(bonus);
            // Commit ONLY the accepted prefix (id_last + accepted drafts).
            int Tacc = (int)accepted_drafts.size() + 1;
            model.draft_inject_features(cmd, Tacc, cur_pos, 0, kv_slot);
            if (model.prefix_reuse_enabled) {
                if (pool_mode) model.prefix_pool_commit(vtoks.data(), Tacc, cur_pos, kv_slot);
                else model.prefix_commit(vtoks.data(), Tacc, cur_pos);
            }
            cur_pos += Tacc;
            id_last = bonus;
        }
        // Scalar tail near MAX_SEQ boundary (or if the spec loop broke early):
        // exact base-path sampling.
        while (!stopped && !g_stop && (int)out_ids.size() < max_tokens
               && cur_pos < (int)model.MAX_SEQ) {
            model.forward(&id_last, 1, cur_pos, cmd, true, false, true, kv_slot);
            cur_pos++;
            logits = model.lm_head_rows(cmd, 0, 1);
            if (use_grammar) maybe_mask(logits.data(), grammar);
            int32_t next = smp.sample(logits.data(), V, recent);
            if (use_grammar) grammar->accept(next);
            id_last = next;
            emit_tok(next);
        }
        if (g_stop) gr.finish_reason = "stop";
        gr.spec_cycles = cycles;
        gr.spec_drafted = drafted_total;
        gr.spec_accepted = accepted_total;
        gr.spec_tau = cycles ? 1.0 + (double)accepted_total / (double)cycles : 0.0;
        gr.spec_accept_rate = drafted_total ? (double)accepted_total / (double)drafted_total : 0.0;
        gr.draft_ms = draft_ms;
        gr.verify_ms = verify_ms;
        } else {
        // DFlash greedy speculative loop. The target verify forward runs with
        // auto_inject_draft=false, verify_decode_attn=true, commit_prefix=false;
        // only the accepted prefix (Tacc) is injected and prefix_commit'ed so
        // rejected suffix KV never enters kv_token_history.
        if (use_grammar && !greedy_gpu) maybe_mask(logits.data(), grammar);
        int32_t id_last = greedy_gpu ? gpu_row.id : host_argmax(logits.data());
        if (use_grammar) grammar->accept(id_last);
        emit_tok(id_last);
        if (g_stop) { gr.finish_reason = "stop"; stopped = true; }

        int spec_nmax_val = 4;
        int nmax = parse_dflash_spec_nmax((int)model.draft->block_size, (int)model.MAX_T, &spec_nmax_val);
        const int block_T = (int)model.draft->block_size;
        // P1 #2: greedy fast_cycle is disabled whenever a JSON grammar is active.
        // The grammar path keeps the single-pass lm_head_rows_from(..., nmax_use)
        // route (one lm_head weight pass per cycle); masked per-row argmax via
        // argmax_rows_from(..., cn=1) in a loop would re-stream the full embed
        // matrix nmax_use times per cycle.
        const bool fast_cycle = env_on_greedy("IRIS_DFLASH_FAST_CYCLE")
            && !use_grammar
            && model.p_argmax.pipe != VK_NULL_HANDLE && model.dump_dir.empty();
        // Adaptive greedy reads the top1-top2 logit margin directly from the GPU
        // argmax_rows kernel on fast_cycle (zero logit download), or from the CPU
        // draft logit rows when fast_cycle is off (e.g. JSON grammar active).
        const bool gpu_adaptive_greedy = adaptive_nmax && fast_cycle && model.argmax_margin_ok;
        const bool adaptive_greedy = adaptive_nmax && (!fast_cycle || model.argmax_margin_ok);
        const int block_cap = std::min(block_T - 1, std::max(0, (int)model.MAX_T - 1));
        const char* spec_nmax_env = std::getenv("IRIS_DFLASH_SPEC_NMAX");
        const bool spec_nmax_set = spec_nmax_env && spec_nmax_env[0] != '\0';
        const int nmax_ceiling = adaptive_greedy
            ? (spec_nmax_set ? spec_nmax_val : block_cap)
            : nmax;
        iris_dflash_adaptive::NmaxEma ema_ctrl_g;
        const bool spec_trace = env_on_greedy("IRIS_DFLASH_SPEC_TRACE");
        int cycles = 0, drafted_total = 0, accepted_total = 0;
        double draft_ms = 0.0, verify_ms = 0.0;

        while (!stopped && !g_stop && (int)out_ids.size() < max_tokens) {
            // Match the CLI headroom check: keep block_T (8) positions in bounds.
            if (cur_pos + block_T > (int)model.MAX_SEQ) break;
            auto c0 = std::chrono::steady_clock::now();
            int nmax_use = nmax;
            int nmax_ema = 0;
            bool ema_probe = false;
            double ema_at_dec = 0.0;
            int room = (int)model.MAX_SEQ - cur_pos - 1;
            if (adaptive_greedy) {
                ema_at_dec = ema_ctrl_g.ema();
                nmax_ema = ema_ctrl_g.cap_for_cycle(nmax_ceiling);
                ema_probe = ema_ctrl_g.probe_this_cycle();
                nmax_use = nmax_ema;
            }
            if (nmax_use > room) nmax_use = room > 0 ? room : 0;
            model.draft_block_forward_nolh(cmd, id_last, block_T, cur_pos, kv_slot);
            std::vector<int32_t> drafts;
            std::vector<JsonGrammarGuard> gsnaps;
            if (use_grammar) gsnaps.push_back(*grammar);
            bool gate_bail = false;
            float conf0 = 0.0f;
            if (nmax_use > 0) {
                if (fast_cycle) {
                    auto dam = model.argmax_rows_from(cmd, model.b_draft_out, 1, nmax_use, false, false, -1, 0, gpu_adaptive_greedy);
                    if (gpu_adaptive_greedy) {
                        iris_dflash_adaptive::GateStepper gate(greedy_conf_th);
                        for (size_t r = 0; r < dam.size(); ++r) {
                            const float conf = iris_dflash_adaptive::margin_to_conf(dam[r].margin);
                            if (r == 0) conf0 = conf;
                            if (!gate.step(conf)) { gate_bail = gate.bail(); break; }
                            drafts.push_back(dam[r].id);
                        }
                    } else {
                        for (const auto& a : dam) drafts.push_back(a.id);
                    }
                } else {
                    auto dlog = model.lm_head_rows_from(cmd, model.b_draft_out, 1, nmax_use, false);
                    iris_dflash_adaptive::GateStepper gate(greedy_conf_th);
                    for (int r = 0; r < nmax_use; ++r) {
                        if (use_grammar) maybe_mask(&dlog[(size_t)r * model.cfg.vocab], &gsnaps.back());
                        int32_t dr;
                        if (adaptive_greedy) {
                            // Greedy confidence: margin top1 - top2 mapped to a
                            // probability-peak-equivalent value in [0,1). Gate
                            // breaks at the first miss before the target forward;
                            // strict prefix truncation keeps greedy output
                            // bit-identical to the fixed-nmax loop.
                            float margin = 0.0f;
                            dr = host_argmax_margin(&dlog[(size_t)r * model.cfg.vocab], &margin);
                            const float conf = iris_dflash_adaptive::margin_to_conf(margin);
                            if (r == 0) conf0 = conf;
                            if (!gate.step(conf)) { gate_bail = gate.bail(); break; }
                        } else {
                            dr = host_argmax(&dlog[(size_t)r * model.cfg.vocab]);
                        }
                        drafts.push_back(dr);
                        if (use_grammar) {
                            JsonGrammarGuard next_g = gsnaps.back();
                            bool closed_thought = next_g.accept(dr);
                            gsnaps.push_back(std::move(next_g));
                            if (closed_thought) break;
                        }
                    }
                }
            }
            auto c1 = std::chrono::steady_clock::now();
            int m = (int)drafts.size();
            std::vector<int> vtoks;
            vtoks.reserve((size_t)m + 1);
            vtoks.push_back(id_last);
            for (int32_t d : drafts) vtoks.push_back(d);
            model.forward(vtoks.data(), m + 1, cur_pos, cmd, false, true, false, kv_slot);
            std::vector<int32_t> accepted_drafts;
            int32_t bonus = -1;
            bool boundary_hit = false;
            if (fast_cycle) {
                // fast_cycle implies !use_grammar here (see the P1 #2 gate above).
                auto vid = model.argmax_rows_from(cmd, model.b_y, 0, m + 1, true, true);
                int i = 0;
                for (; i < m; ++i) {
                    int32_t pred = vid[(size_t)i].id;
                    if (pred == drafts[i]) {
                        if (use_grammar && !gsnaps[(size_t)i].is_active() && gsnaps[(size_t)i + 1].is_active()) {
                            bonus = pred;
                            boundary_hit = true;
                            break;
                        }
                        accepted_drafts.push_back(drafts[i]);
                    } else { bonus = pred; break; }
                }
                if (bonus < 0) bonus = vid[(size_t)m].id;
            } else {
                auto vlog = model.lm_head_rows_from(cmd, model.b_y, 0, m + 1, true, true);
                int i = 0;
                for (; i < m; ++i) {
                    if (use_grammar) maybe_mask(&vlog[(size_t)i * model.cfg.vocab], &gsnaps[(size_t)i]);
                    int32_t pred = host_argmax(&vlog[(size_t)i * model.cfg.vocab]);
                    if (pred == drafts[i]) {
                        if (use_grammar && !gsnaps[(size_t)i].is_active() && gsnaps[(size_t)i + 1].is_active()) {
                            bonus = pred;
                            boundary_hit = true;
                            break;
                        }
                        accepted_drafts.push_back(drafts[i]);
                    } else { bonus = pred; break; }
                }
                if (bonus < 0) {
                    if (use_grammar) maybe_mask(&vlog[(size_t)m * model.cfg.vocab], &gsnaps[(size_t)m]);
                    bonus = host_argmax(&vlog[(size_t)m * model.cfg.vocab]);
                }
            }
            if (use_grammar) {
                if (boundary_hit) {
                    *grammar = gsnaps[accepted_drafts.size() + 1];
                } else {
                    *grammar = gsnaps[accepted_drafts.size()];
                    grammar->accept(bonus);
                }
            }
            auto c2 = std::chrono::steady_clock::now();
            double cd = std::chrono::duration<double, std::milli>(c1 - c0).count();
            double cv = std::chrono::duration<double, std::milli>(c2 - c1).count();
            draft_ms += cd;
            verify_ms += cv;
            cycles++;
            drafted_total += m;
            accepted_total += (int)accepted_drafts.size();
            if (adaptive_greedy)
                ema_ctrl_g.note_cycle(nmax_ema, (int)accepted_drafts.size());
            if (spec_trace) {
                if (adaptive_greedy) {
                    std::fprintf(stderr,
                                 "SERVE_SEL_TRACE cycle=%d accepted=%d drafted=%d nmax_use=%d nmax_ema=%d ema=%.3f probe=%d bail=%d conf0=%.3f c_draft_ms=%.3f c_verify_ms=%.3f\n",
                                 cycles - 1, (int)accepted_drafts.size(), m, nmax_use, nmax_ema, ema_at_dec,
                                 ema_probe ? 1 : 0, gate_bail ? 1 : 0, conf0, cd, cv);
                } else {
                    std::fprintf(stderr,
                                 "SERVE_SEL_TRACE cycle=%d accepted=%d drafted=%d nmax_use=%d c_draft_ms=%.3f c_verify_ms=%.3f\n",
                                 cycles - 1, (int)accepted_drafts.size(), m, nmax_use, cd, cv);
                }
                std::fflush(stderr);
            }
            // Stream each accepted token, then the bonus token.
            for (int32_t tok : accepted_drafts) {
                if (stopped || (int)out_ids.size() >= max_tokens) break;
                emit_tok(tok);
            }
            if (!stopped && (int)out_ids.size() < max_tokens) emit_tok(bonus);
            // Commit ONLY the accepted prefix (id_last + accepted drafts).
            int Tacc = (int)accepted_drafts.size() + 1;
            model.draft_inject_features(cmd, Tacc, cur_pos, 0, kv_slot);
            if (model.prefix_reuse_enabled) {
                if (pool_mode) model.prefix_pool_commit(vtoks.data(), Tacc, cur_pos, kv_slot);
                else model.prefix_commit(vtoks.data(), Tacc, cur_pos);
            }
            cur_pos += Tacc;
            id_last = bonus;
        }
        // Scalar tail near MAX_SEQ boundary (or if the spec loop broke early).
        while (!stopped && !g_stop && (int)out_ids.size() < max_tokens
               && cur_pos < (int)model.MAX_SEQ) {
            model.forward(&id_last, 1, cur_pos, cmd, true, false, true, kv_slot);
            cur_pos++;
            if (greedy_gpu) gpu_row = model.argmax_rows_from(cmd, model.b_y, 0, 1, true)[0];
            else {
                logits = model.lm_head_rows(cmd, 0, 1);
                if (use_grammar) maybe_mask(logits.data(), grammar);
            }
            int32_t next = greedy_gpu ? gpu_row.id : host_argmax(logits.data());
            if (use_grammar) grammar->accept(next);
            id_last = next;
            emit_tok(next);
        }
        if (g_stop) gr.finish_reason = "stop";
        gr.spec_cycles = cycles;
        gr.spec_drafted = drafted_total;
        gr.spec_accepted = accepted_total;
        gr.spec_tau = cycles ? 1.0 + (double)accepted_total / (double)cycles : 0.0;
        gr.spec_accept_rate = drafted_total ? (double)accepted_total / (double)drafted_total : 0.0;
        gr.draft_ms = draft_ms;
        gr.verify_ms = verify_ms;
        } // end greedy (temp<=0) spec branch
    } else {
        bool ring_done = false;
        if (greedy_gpu && !spec_req) {
            // IRIS_DECODE_RING=1 (default OFF): opt-in two-slot decode command-buffer
            // ring. Fails closed (returns false, emits nothing) when unavailable, then
            // the legacy per-token loop below runs unchanged.
            ring_done = model.decode_ring_greedy(gpu_row.id, cur_pos, kv_slot, max_tokens,
                                                 [&](int32_t ntok) -> bool {
                if (g_stop || cancelled()) { gr.finish_reason = "stop"; return false; }
                out_ids.push_back(ntok);
                recent.push_back(ntok);
                if (is_eos_token(st.eos_ids, ntok)) { gr.finish_reason = "stop"; return false; }
                std::string frag = utf8_buf.push(st.tok->decode(std::vector<int32_t>{ntok}));
                if (on_fragment && !frag.empty()) on_fragment(frag);
                if (cancelled()) { gr.finish_reason = "stop"; return false; }
                return true;
            });
        }
        if (!ring_done) {
        for (int step = 0; step < max_tokens; ++step) {
            if (g_stop || cancelled()) { gr.finish_reason = "stop"; break; }
            if (use_grammar && !greedy_gpu) maybe_mask(logits.data(), grammar);
            int32_t ntok = greedy_gpu ? gpu_row.id : smp.sample(logits.data(), model.cfg.vocab, recent);
            if (use_grammar) grammar->accept(ntok);
            out_ids.push_back(ntok);
            recent.push_back(ntok);
            // Stop tokens terminate the turn cleanly: never decode or emit their
            // text (<turn|>, <eos>) into the response content.
            if (is_eos_token(st.eos_ids, ntok)) {
                gr.finish_reason = "stop";
                break;
            }
            std::string frag = utf8_buf.push(st.tok->decode(std::vector<int32_t>{ntok}));
            if (on_fragment && !frag.empty()) on_fragment(frag);
            if (cancelled()) { gr.finish_reason = "stop"; break; }
            if (step + 1 < max_tokens) {
                model.forward(&ntok, 1, cur_pos, cmd, true, false, true, kv_slot);
                cur_pos++;
                if (greedy_gpu) gpu_row = model.argmax_rows_from(cmd, model.b_y, 0, 1, true)[0];
                else logits = model.lm_head_rows(cmd, 0, 1);
            }
        }
        }
    }
    {
        std::string utail = utf8_buf.flush();
        if (on_fragment && !utail.empty()) on_fragment(utail);
    }
    cmd.submit_wait();
    auto t_end = std::chrono::steady_clock::now();
    gr.completion_tokens = (int)out_ids.size();
    gr.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_gen0).count();
    gr.total_ms = std::chrono::duration<double, std::milli>(t_end - t_enter).count();

    if (gr.cached_tokens > 0) ++st.prefix_kv_hits;
    else ++st.prefix_kv_misses;
    if (plan.fuzzy_hit) {
        ++st.fuzzy_prefix_hits;
        st.fuzzy_saved_tokens += (uint64_t)std::max(0, plan.fuzzy_saved_tok);
    }
    if (!st.prefix_slot_hits.empty() && st.prefix_slot_misses.size() == st.prefix_slot_hits.size()) {
        const int nslots = (int)st.prefix_slot_hits.size();
        const int si = std::max(0, std::min(kv_slot, nslots - 1));
        if (gr.cached_tokens > 0) ++st.prefix_slot_hits[(size_t)si];
        else ++st.prefix_slot_misses[(size_t)si];
    }
    if (pool_mode) {
        if (pool_plan.switched_slot) ++st.prefix_slot_switches;
        if (pool_plan.evicted) ++st.prefix_slot_evictions;
    }
    ++st.requests;
    ++st.chat_requests;
    if (gr.dflash_enabled) {
        st.spec_cycles += (uint64_t)gr.spec_cycles;
        st.spec_drafted += (uint64_t)gr.spec_drafted;
        st.spec_accepted += (uint64_t)gr.spec_accepted;
        st.spec_draft_ms += gr.draft_ms;
        st.spec_verify_ms += gr.verify_ms;
        std::fprintf(stderr,
                     "SERVE_SPEC cycles=%d drafted=%d accepted=%d tau=%.3f accept_rate=%.3f "
                     "draft_ms=%.1f verify_ms=%.1f sampled=%d\n",
                     gr.spec_cycles, gr.spec_drafted, gr.spec_accepted, gr.spec_tau,
                     gr.spec_accept_rate, gr.draft_ms, gr.verify_ms,
                     (int)gr.spec_sampled);
    }
    std::fprintf(stderr,
                 "SERVE_REQ n=%llu prompt_tokens=%d cached_tokens=%d computed_tokens=%d "
                 "prev_valid=%d reuse_pos=%d divergence=%d draft_kv_reset=%d exact_hit=%d "
                 "fuzzy_hit=%d fuzzy_saved_tok=%d fuzzy_delta=%d "
                 "completion_tokens=%d prefill_ms=%.3f decode_ms=%.3f total_ms=%.3f "
                 "slot=%d switch=%d evict=%d\n",
                 (unsigned long long)st.requests, gr.prompt_tokens, gr.cached_tokens, gr.computed_tokens,
                 plan.prev_valid, plan.reuse_pos, (int)plan.divergence, (int)plan.draft_kv_reset,
                 (int)plan.exact_hit, (int)plan.fuzzy_hit, plan.fuzzy_saved_tok, plan.fuzzy_delta,
                 gr.completion_tokens, gr.prefill_ms, gr.decode_ms, gr.total_ms,
                 kv_slot, (int)pool_plan.switched_slot, (int)pool_plan.evicted);
    std::fflush(stderr);
}

void handle_chat(int fd, ServerState& st, const std::string& body, uint64_t chat_seq, bool& headers_sent) {
    Json root;
    try {
        root = parse_json(body);
    } catch (const std::exception& e) {
        send_error_json(fd, 400, std::string("malformed JSON: ") + e.what());
        return;
    }
    ChatParams cp;
    std::string err;
    if (!parse_chat_params(root, *st.tok, st.max_seq, cp, err)) {
        send_error_json(fd, 400, err);
        return;
    }

    // Render chat template and tokenize. tool_choice="none" omits tool declarations
    // from the prompt (clean suppression without a grammar engine).
    std::string prompt;
    std::vector<int32_t> ids32;
    std::vector<ChatMessage> safe_msgs;
    try {
        static const std::vector<ToolDef> kNoTools;
        std::vector<ToolDef> named_tools;
        const std::vector<ToolDef>& declared = cp.tools_enabled ? cp.tools : kNoTools;
        const std::vector<ToolDef>* render_tools = &declared;
        if (cp.tools_enabled && cp.tool_choice == "function") {
            for (const auto& t : declared) {
                if (t.name == cp.tool_choice_function) named_tools.push_back(t);
            }
            if (!named_tools.empty()) render_tools = &named_tools;
        }
        if (cp.response_format == "json_schema" && !cp.response_schema_json.empty()) {
            const Json* addl = cp.response_schema.find("additionalProperties");
            const bool no_extra = (addl && addl->is_bool() && !addl->as_bool());
            std::string inst = cp.tools_enabled
                ? "When emitting your final response (not a tool call), you MUST respond with ONLY a single valid JSON object conforming strictly to this JSON Schema"
                : "You MUST respond with ONLY a single valid JSON object conforming strictly to this JSON Schema";
            if (!cp.response_schema_name.empty()) inst += " (" + cp.response_schema_name + ")";
            inst += ". Use the exact property names, types, enum values, include every required key";
            if (no_extra) inst += ", and do not include any extra keys";
            inst += " (no markdown fences or extra text):\n" + cp.response_schema_json;
            if (!cp.messages.empty() && (cp.messages[0].role == "system" || cp.messages[0].role == "developer")) {
                cp.messages[0].content = cp.messages[0].content.empty() ? inst : (inst + "\n\n" + cp.messages[0].content);
            } else {
                cp.messages.insert(cp.messages.begin(), ChatMessage{"system", inst, {}, "", "", ""});
            }
        } else if (cp.response_format == "json_object") {
            std::string inst = cp.tools_enabled
                ? "When emitting your final response (not a tool call), respond with ONLY a single valid JSON object (no markdown fences or extra text)."
                : "Respond with ONLY a single valid JSON object (no markdown fences or extra text).";
            if (!cp.messages.empty() && (cp.messages[0].role == "system" || cp.messages[0].role == "developer")) {
                cp.messages[0].content = cp.messages[0].content.empty() ? inst : (inst + "\n\n" + cp.messages[0].content);
            } else {
                cp.messages.insert(cp.messages.begin(), ChatMessage{"system", inst, {}, "", "", ""});
            }
        }
        if (cp.stream && (cp.response_format == "json_schema" || cp.response_format == "json_object")) {
            std::fprintf(stderr, "iris-serve note: response_format=%s on stream=true uses prompt injection only (no post-gen validation/repair)\n",
                         cp.response_format.c_str());
        }
        auto sanitize_json_strings = [](auto& self, Json& j) -> void {
            if (j.is_string()) {
                j.str = sanitize_control_markers(std::move(j.str));
            } else if (j.is_array()) {
                for (auto& el : j.arr) self(self, el);
            } else if (j.is_object()) {
                for (auto& kv : j.obj) {
                    kv.first = sanitize_control_markers(std::move(kv.first));
                    self(self, kv.second);
                }
            }
        };
        safe_msgs = cp.messages;
        for (auto& m : safe_msgs) {
            m.content = sanitize_control_markers(std::move(m.content));
            m.reasoning_content = sanitize_control_markers(std::move(m.reasoning_content));
            m.name = sanitize_control_markers(std::move(m.name));
            for (auto& tc : m.tool_calls) {
                tc.name = sanitize_control_markers(std::move(tc.name));
                tc.arguments = sanitize_control_markers(std::move(tc.arguments));
            }
        }
        std::vector<ToolDef> safe_tools = *render_tools;
        for (auto& t : safe_tools) {
            t.name = sanitize_control_markers(std::move(t.name));
            t.description = sanitize_control_markers(std::move(t.description));
            sanitize_json_strings(sanitize_json_strings, t.parameters);
        }
        prompt = st.tok->render_chat(safe_msgs, cp.think, true, safe_tools, false);
        ids32 = st.tok->encode(prompt);
    } catch (const std::exception& e) {
        send_error_json(fd, 500, std::string("tokenization failed: ") + e.what());
        return;
    }
    std::vector<int> ids(ids32.begin(), ids32.end());
    const int P = (int)ids.size();
    if (P <= 0) {
        send_error_json(fd, 400, "empty prompt after tokenization");
        return;
    }
    if (P >= st.max_seq) {
        send_error_json(fd, 400, "prompt exceeds max_seq (" + std::to_string(st.max_seq) + ")");
        return;
    }
    int remaining = st.max_seq - P;
    if (cp.max_tokens > remaining) cp.max_tokens = remaining;
    if (cp.max_tokens <= 0) {
        send_error_json(fd, 400, "no remaining context for completion");
        return;
    }

    const long long created = now_epoch();
    const std::string id = "chatcmpl-" + std::to_string(chat_seq) + "-" + std::to_string(created);
    const std::string model_name = st.model_name;
    auto make_call_id = [&](int idx) {
        return "call_" + std::to_string(chat_seq) + "_" + std::to_string(idx);
    };

    // When the template ends with a tool response and thinking is enabled it
    // appends "<|channel>thought\n" without "<|turn>model\n": the model resumes
    // mid-thought, so the output parser starts inside the reasoning channel.
    bool initial_reasoning = false;
    if (cp.tools_enabled && cp.think && !cp.messages.empty() &&
        cp.messages.back().role == "tool") {
        // Find the last non-tool message. If it is an assistant turn carrying
        // tool_calls and only trailing tool messages follow it, the template
        // ends with "<|channel>thought\n" (see render_chat) and the model
        // resumes mid-thought. This must use the LAST assistant tool_calls
        // turn so multi-round histories (asst(tc1), tool, asst(tc2), tool)
        // also start inside the reasoning channel.
        size_t i = cp.messages.size();
        while (i > 0 && cp.messages[i - 1].role == "tool") --i;
        if (i > 0) {
            const auto& m = cp.messages[i - 1];
            if ((m.role == "assistant" || m.role == "model") && !m.tool_calls.empty())
                initial_reasoning = true;
        }
    }

    // Opt-in IRIS_SERVE_JSON_GRAMMAR=1 (Pod #30): compile schema once per request.
    JsonSchemaGraph jgram_graph;
    JsonGrammarGuard jgram_guard;
    const bool ends_in_thought = (prompt.size() >= 18 &&
        prompt.compare(prompt.size() - 18, 18, "<|channel>thought\n") == 0);
    const bool jgram_req = st.json_grammar_enabled && !st.microbatch_enabled && !cp.tools_enabled &&
        (cp.response_format == "json_schema" || cp.response_format == "json_object");
    if (jgram_req) {
        if (cp.response_format == "json_schema") {
            jgram_graph = JsonSchemaGraph::compile(cp.response_schema);
        } else {
            jgram_graph = JsonSchemaGraph::compile_any_object();
        }
        if (jgram_graph.valid) {
            jgram_guard.init(&st.json_vocab, &jgram_graph, cp.think, ends_in_thought);
        }
    }
    JsonGrammarGuard* jgram_ptr = jgram_guard.enabled() ? &jgram_guard : nullptr;

    if (cp.stream) {
        std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                          "Cache-Control: no-cache\r\nConnection: close\r\n\r\n";
        headers_sent = true;
        if (!write_all(fd, hdr.data(), hdr.size())) return;
        std::atomic<bool> cancel{false};
        auto send_sse = [&](const std::string& payload) {
            std::string ev = "data: " + payload + "\n\n";
            if (!write_all(fd, ev.data(), ev.size())) cancel.store(true);
        };
        send_sse("{\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                 std::to_string(created) + ",\"model\":\"" + json_escape(model_name) +
                 "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}");
        StopFilter stop_filter(cp.stop);
        auto send_delta = [&](const std::string& field, const std::string& text) {
            if (text.empty()) return;
            send_sse("{\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                     std::to_string(created) + ",\"model\":\"" + json_escape(model_name) +
                     "\",\"choices\":[{\"index\":0,\"delta\":{\"" + field + "\":\"" +
                     json_escape(text) + "\"},\"finish_reason\":null}]}");
        };
        auto on_reasoning = [&](const std::string& s) {
            if (st.reasoning_parse) send_delta("reasoning_content", s);
            else send_delta("content", s);
        };
        auto on_content = [&](const std::string& s) { send_delta("content", s); };

        if (!cp.tools_enabled) {
            ReasoningStreamParser rparser(ends_in_thought);
            auto on_content_stop = [&](const std::string& s) {
                std::string allowed = stop_filter.feed(s);
                if (!allowed.empty()) on_content(allowed);
                if (stop_filter.hit()) cancel.store(true);
            };
            auto feed_text = [&](const std::string& txt) {
                if (txt.empty()) return;
                if (st.reasoning_parse) rparser.feed(txt, on_reasoning, on_content_stop);
                else on_content_stop(txt);
            };
            GenResult gr;
            try {
                run_generation(st, ids, cp.max_tokens, cp.sp, [&](const std::string& frag) {
                    feed_text(frag);
                }, gr, &cancel, jgram_ptr);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "SERVE_ERROR generation: %s\n", e.what());
                send_sse("{\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                         std::to_string(created) + ",\"model\":\"" + json_escape(model_name) +
                         "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}");
                const std::string done = "data: [DONE]\n\n";
                write_all(fd, done.data(), done.size());
                return;
            }
            if (st.reasoning_parse) rparser.flush(on_reasoning, on_content_stop);
            std::string tail = stop_filter.flush();
            if (!stop_filter.hit() && !tail.empty()) on_content(tail);
            if (stop_filter.hit()) gr.finish_reason = "stop";
            send_sse("{\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                     std::to_string(created) + ",\"model\":\"" + json_escape(model_name) +
                     "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + gr.finish_reason +
                     "\"}],\"usage\":" + build_usage_json(gr) + ",\"timings\":" + build_timings_json(gr) + "}");
            const std::string done = "data: [DONE]\n\n";
            write_all(fd, done.data(), done.size());
            return;
        }

        // Tool-aware streaming: reasoning_content / content deltas plus OpenAI
        // delta.tool_calls chunks, finish_reason="tool_calls" when a call was emitted.
        ToolOutputParser tparser(initial_reasoning);
        std::vector<ToolCall> tcs;
        auto on_content_stop = [&](const std::string& s) {
            std::string allowed = stop_filter.feed(s);
            if (!allowed.empty()) on_content(allowed);
            if (stop_filter.hit()) cancel.store(true);
        };
        auto on_reasoning_tool = [&](const std::string& s) {
            if (st.reasoning_parse) send_delta("reasoning_content", s);
            else on_content_stop(s);
        };
        tparser.set_callbacks(on_reasoning_tool, on_content_stop,
                              [&](const std::string& name, const std::string& args) {
            int idx = (int)tcs.size();
            std::string cid = make_call_id(idx);
            tcs.push_back({cid, name, args});
            std::string tcj = "{\"index\":" + std::to_string(idx) +
                              ",\"id\":\"" + json_escape(cid) +
                              "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                              json_escape(name) + "\",\"arguments\":\"" + json_escape(args) + "\"}}";
            send_sse("{\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                     std::to_string(created) + ",\"model\":\"" + json_escape(model_name) +
                     "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[" + tcj +
                     "]},\"finish_reason\":null}]}");
        });
        GenResult gr;
        try {
            run_generation(st, ids, cp.max_tokens, cp.sp, [&](const std::string& frag) {
                tparser.feed(frag);
                if (tparser.terminal()) cancel.store(true);
            }, gr, &cancel);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "SERVE_ERROR generation: %s\n", e.what());
            send_sse("{\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                     std::to_string(created) + ",\"model\":\"" + json_escape(model_name) +
                     "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}");
            const std::string done = "data: [DONE]\n\n";
            write_all(fd, done.data(), done.size());
            return;
        }
        tparser.flush();
        std::string tail = stop_filter.flush();
        if (!stop_filter.hit() && !tail.empty()) on_content(tail);
        if (tparser.had_invalid_tool_call())
            std::fprintf(stderr, "iris-serve WARN malformed or truncated tool_call fallback (stream)\n");
        if (stop_filter.hit()) gr.finish_reason = "stop";
        if (!tcs.empty()) gr.finish_reason = "tool_calls";
        send_sse("{\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                 std::to_string(created) + ",\"model\":\"" + json_escape(model_name) +
                 "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + gr.finish_reason +
                 "\"}],\"usage\":" + build_usage_json(gr) + ",\"timings\":" + build_timings_json(gr) + "}");
        const std::string done = "data: [DONE]\n\n";
        write_all(fd, done.data(), done.size());
        return;
    }

    std::atomic<bool> cancel{false};
    StopFilter stop_filter(cp.stop);
    GenResult gr;

    auto enforce_response_format = [&](std::string& content, std::string& reasoning) {
        if (!((cp.response_format == "json_schema" || cp.response_format == "json_object") &&
              gr.finish_reason == "stop")) return;
        if (cancel.load() || g_stop || stop_filter.hit()) return;
        auto check_rf = [&](const std::string& txt, std::string& out_clean, std::string& out_err) -> bool {
            std::string cleaned = strip_json_fences(txt);
            Json parsed;
            try {
                parsed = parse_json(cleaned);
            } catch (const std::exception& e) {
                std::string extracted = extract_balanced_json_object(cleaned);
                if (!extracted.empty()) {
                    try {
                        parsed = parse_json(extracted);
                    } catch (const std::exception& e2) {
                        out_err = std::string("invalid JSON: ") + e2.what();
                        return false;
                    }
                } else {
                    out_err = std::string("invalid JSON: ") + e.what();
                    return false;
                }
            }
            if (!parsed.is_object()) {
                out_err = "response must be a JSON object";
                return false;
            }
            if (cp.response_format == "json_schema" &&
                !validate_json_schema(parsed, cp.response_schema, out_err)) {
                return false;
            }
            out_clean = json_serialize(parsed);
            return true;
        };
        std::string clean_json, v_err;
        if (check_rf(content, clean_json, v_err)) {
            content = std::move(clean_json);
            return;
        }
        std::fprintf(stderr, "iris-serve WARN response_format validation failed (%s); attempting 1 repair retry\n",
                     v_err.c_str());
        try {
            std::vector<ChatMessage> rmsgs = safe_msgs;
            rmsgs.push_back(ChatMessage{"assistant", sanitize_control_markers(content), {}, "", "", ""});
            rmsgs.push_back(ChatMessage{"user",
                "Your previous JSON output failed schema validation: " + sanitize_control_markers(v_err) +
                ". Output ONLY a single corrected valid JSON object matching the schema exactly.",
                {}, "", "", ""});
            static const std::vector<ToolDef> kNoToolsR;
            std::string rprompt = st.tok->render_chat(rmsgs, cp.think, true, kNoToolsR, false);
            std::vector<int32_t> rids32 = st.tok->encode(rprompt);
            std::vector<int> rids(rids32.begin(), rids32.end());
            int rrem = st.max_seq - (int)rids.size();
            if (rids.empty() || rrem < 64) {
                std::fprintf(stderr, "iris-serve WARN response_format repair retry skipped (remaining ctx=%d)\n", rrem);
                return;
            }
            int rmax = std::min(cp.max_tokens, rrem);
            std::atomic<bool> rcancel{false};
            StopFilter rstop(cp.stop);
            GenResult rgr;
            std::string rraw;
            SampleParams rsp = cp.sp;
            rsp.seed ^= 0x9e3779b97f4a7c15ULL;
            if (rsp.temp > 0.2f) rsp.temp = 0.2f;
            JsonGrammarGuard retry_guard;
            JsonGrammarGuard* retry_gptr = nullptr;
            if (jgram_req && jgram_graph.valid) {
                const bool retry_in_thought = (rprompt.size() >= 18 &&
                    rprompt.compare(rprompt.size() - 18, 18, "<|channel>thought\n") == 0);
                retry_guard.init(&st.json_vocab, &jgram_graph, cp.think, retry_in_thought);
                retry_gptr = retry_guard.enabled() ? &retry_guard : nullptr;
            }
            std::string rreason, rcont;
            ReasoningStreamParser rrparser;
            auto r_on_reason = [&](const std::string& s) { rreason += s; };
            auto r_on_cont = [&](const std::string& s) {
                std::string allowed = rstop.feed(s);
                if (!allowed.empty()) rcont += allowed;
                if (rstop.hit()) rcancel.store(true);
            };
            run_generation(st, rids, rmax, rsp, [&](const std::string& frag) {
                if (st.reasoning_parse) rrparser.feed(frag, r_on_reason, r_on_cont);
                else r_on_cont(frag);
            }, rgr, &rcancel, retry_gptr);
            if (st.reasoning_parse) rrparser.flush(r_on_reason, r_on_cont);
            std::string rtail = rstop.flush();
            if (!rstop.hit()) rcont += rtail;
            if (rstop.hit()) rgr.finish_reason = "stop";
            std::string rclean, rerr;
            if (check_rf(rcont, rclean, rerr)) {
                const double orig_ms = gr.total_ms;
                content = std::move(rclean);
                reasoning = std::move(rreason);
                gr.finish_reason = rgr.finish_reason;
                gr.prompt_tokens = rgr.prompt_tokens;
                gr.cached_tokens = rgr.cached_tokens;
                gr.computed_tokens = rgr.computed_tokens;
                gr.completion_tokens = rgr.completion_tokens;
                gr.queue_ms = rgr.queue_ms;
                gr.prefill_ms = rgr.prefill_ms;
                gr.decode_ms = rgr.decode_ms;
                gr.total_ms = rgr.total_ms;
                gr.dflash_enabled = rgr.dflash_enabled;
                gr.spec_cycles = rgr.spec_cycles;
                gr.spec_drafted = rgr.spec_drafted;
                gr.spec_accepted = rgr.spec_accepted;
                gr.spec_tau = rgr.spec_tau;
                gr.spec_accept_rate = rgr.spec_accept_rate;
                gr.draft_ms = rgr.draft_ms;
                gr.verify_ms = rgr.verify_ms;
                std::fprintf(stderr, "iris-serve info response_format repair retry succeeded (orig_total_ms=%.1f retry_total_ms=%.1f)\n",
                             orig_ms, rgr.total_ms);
            } else {
                std::fprintf(stderr, "iris-serve WARN response_format repair retry still invalid (%s; retry_total_ms=%.1f)\n",
                             rerr.c_str(), rgr.total_ms);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "iris-serve WARN response_format repair retry error: %s\n", e.what());
        }
    };

    if (cp.tools_enabled) {
        ToolOutputParser tparser(initial_reasoning);
        std::vector<ToolCall> tcs;
        std::string reasoning, content;
        tparser.set_callbacks(
            [&](const std::string& s) {
                if (st.reasoning_parse) reasoning += s;
                else {
                    std::string allowed = stop_filter.feed(s);
                    if (!allowed.empty()) content += allowed;
                    if (stop_filter.hit()) cancel.store(true);
                }
            },
            [&](const std::string& s) {
                std::string allowed = stop_filter.feed(s);
                if (!allowed.empty()) content += allowed;
                if (stop_filter.hit()) cancel.store(true);
            },
            [&](const std::string& name, const std::string& args) {
                tcs.push_back({make_call_id((int)tcs.size()), name, args});
            });
        try {
            run_generation(st, ids, cp.max_tokens, cp.sp, [&](const std::string& frag) {
                tparser.feed(frag);
                if (tparser.terminal()) cancel.store(true);
            }, gr, &cancel);
        } catch (const std::exception& e) {
            send_error_json(fd, 500, std::string("generation failed: ") + e.what());
            return;
        }
        tparser.flush();
        std::string tail = stop_filter.flush();
        if (!stop_filter.hit()) content += tail;
        if (tparser.had_invalid_tool_call())
            std::fprintf(stderr, "iris-serve WARN malformed or truncated tool_call fallback (non-stream)\n");
        if (stop_filter.hit()) gr.finish_reason = "stop";
        if (!tcs.empty()) gr.finish_reason = "tool_calls";
        else enforce_response_format(content, reasoning);

        std::string msg_json = "{\"role\":\"assistant\",\"content\":\"" + json_escape(content) + "\"";
        if (!reasoning.empty())
            msg_json += ",\"reasoning_content\":\"" + json_escape(reasoning) + "\"";
        if (!tcs.empty()) {
            msg_json += ",\"tool_calls\":[";
            for (size_t i = 0; i < tcs.size(); ++i) {
                if (i) msg_json += ",";
                msg_json += "{\"id\":\"" + json_escape(tcs[i].id) +
                            "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                            json_escape(tcs[i].name) + "\",\"arguments\":\"" +
                            json_escape(tcs[i].arguments) + "\"}}";
            }
            msg_json += "]";
        }
        msg_json += "}";
        std::string resp = "{\"id\":\"" + id + "\",\"object\":\"chat.completion\",\"created\":" +
                           std::to_string(created) + ",\"model\":\"" + json_escape(model_name) +
                           "\",\"choices\":[{\"index\":0,\"message\":" + msg_json +
                           ",\"logprobs\":null,\"finish_reason\":\"" + gr.finish_reason +
                           "\"}],\"usage\":" + build_usage_json(gr) +
                           ",\"timings\":" + build_timings_json(gr) + "}";
        send_response(fd, 200, "application/json", resp);
        return;
    }

    std::string reasoning, content;
    ReasoningStreamParser rparser(ends_in_thought);
    auto ns_on_reason = [&](const std::string& s) { reasoning += s; };
    auto ns_on_cont = [&](const std::string& s) {
        std::string allowed = stop_filter.feed(s);
        if (!allowed.empty()) content += allowed;
        if (stop_filter.hit()) cancel.store(true);
    };
    try {
        run_generation(st, ids, cp.max_tokens, cp.sp, [&](const std::string& frag) {
            if (st.reasoning_parse) rparser.feed(frag, ns_on_reason, ns_on_cont);
            else ns_on_cont(frag);
        }, gr, &cancel, jgram_ptr);
    } catch (const std::exception& e) {
        send_error_json(fd, 500, std::string("generation failed: ") + e.what());
        return;
    }
    if (st.reasoning_parse) rparser.flush(ns_on_reason, ns_on_cont);
    std::string tail = stop_filter.flush();
    if (!stop_filter.hit()) content += tail;
    if (stop_filter.hit()) gr.finish_reason = "stop";
    enforce_response_format(content, reasoning);
    std::string msg_json = "{\"role\":\"assistant\",\"content\":\"" + json_escape(content) + "\"";
    if (!reasoning.empty())
        msg_json += ",\"reasoning_content\":\"" + json_escape(reasoning) + "\"";
    msg_json += "}";

    std::string resp = "{\"id\":\"" + id + "\",\"object\":\"chat.completion\",\"created\":" +
                       std::to_string(created) + ",\"model\":\"" + json_escape(model_name) +
                       "\",\"choices\":[{\"index\":0,\"message\":" + msg_json +
                       ",\"logprobs\":null,\"finish_reason\":\"" +
                       gr.finish_reason + "\"}],\"usage\":" + build_usage_json(gr) +
                       ",\"timings\":" + build_timings_json(gr) + "}";
    send_response(fd, 200, "application/json", resp);
}

void handle_client(int fd, ServerState& st, uint64_t conn_seq) {
    bool headers_sent = false;
    try {
    struct timeval tv;
    tv.tv_sec = CLIENT_TIMEOUT_S;
    tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    HttpRequest req;
    int err_status = 0;
    std::string err_msg;
    if (!read_http_request(fd, req, err_status, err_msg)) {
        if (err_status > 0) send_error_json(fd, err_status, err_msg);
        return;
    }

    if (req.method == "GET" && req.path == "/health") {
        uint64_t hits, misses, cycles, drafted, accepted, batches, maxb;
        double dms, vms;
        bool dflag, mben, mbguard;
        int mbmx, pslots;
        uint64_t pssw, psev, fzhits, fzsaved;
        std::vector<uint64_t> pshits, psmiss;
        {
            std::lock_guard<std::mutex> lock(st.gen_mutex);
            hits = st.prefix_kv_hits;
            misses = st.prefix_kv_misses;
            pslots = st.prefix_slots;
            pshits = st.prefix_slot_hits;
            psmiss = st.prefix_slot_misses;
            pssw = st.prefix_slot_switches;
            psev = st.prefix_slot_evictions;
            fzhits = st.fuzzy_prefix_hits;
            fzsaved = st.fuzzy_saved_tokens;
            dflag = st.dflash_flag;
            cycles = st.spec_cycles;
            drafted = st.spec_drafted;
            accepted = st.spec_accepted;
            dms = st.spec_draft_ms;
            vms = st.spec_verify_ms;
            mben = st.microbatch_enabled;
            mbmx = st.microbatch_max;
            mbguard = st.microbatch_guard_fallback;
            batches = st.mb_batches;
            maxb = st.mb_max_batch_seen;
        }
        double tau = cycles ? 1.0 + (double)accepted / (double)cycles : 0.0;
        double ar = drafted ? (double)accepted / (double)drafted : 0.0;
        auto arr_json = [](const std::vector<uint64_t>& v) {
            std::string s = "[";
            for (size_t i = 0; i < v.size(); ++i) {
                if (i) s += ",";
                s += std::to_string(v[i]);
            }
            s += "]";
            return s;
        };
        std::string body = "{\"status\":\"ok\",\"model\":\"" + json_escape(st.model_name) +
                           "\",\"reasoning_format\":\"" + json_escape(st.reasoning_format) +
                           "\",\"prefix_kv_hits\":" + std::to_string(hits) +
                           ",\"prefix_kv_misses\":" + std::to_string(misses) +
                           ",\"prefix_slots\":" + std::to_string(pslots) +
                           ",\"prefix_slot_hits\":" + arr_json(pshits) +
                           ",\"prefix_slot_misses\":" + arr_json(psmiss) +
                           ",\"prefix_slot_switches\":" + std::to_string(pssw) +
                           ",\"prefix_slot_evictions\":" + std::to_string(psev) +
                           ",\"fuzzy_prefix_hits\":" + std::to_string(fzhits) +
                           ",\"fuzzy_saved_tokens\":" + std::to_string(fzsaved) +
                           ",\"dflash_enabled\":" + std::string(dflag ? "true" : "false") +
                           ",\"spec_cycles\":" + std::to_string(cycles) +
                           ",\"spec_tau\":" + jnum(tau) +
                           ",\"spec_accept_rate\":" + jnum(ar) +
                           ",\"draft_ms\":" + jnum(dms) +
                           ",\"verify_ms\":" + jnum(vms) +
                           ",\"microbatch_enabled\":" + std::string(mben ? "true" : "false") +
                           ",\"microbatch_max\":" + std::to_string(mbmx) +
                           ",\"microbatch_guard_fallback\":" + std::string(mbguard ? "true" : "false") +
                           ",\"microbatch_batches\":" + std::to_string(batches) +
                           ",\"microbatch_max_batch_seen\":" + std::to_string(maxb) + "}";
        send_response(fd, 200, "application/json", body);
        return;
    }
    if (req.method == "GET" && req.path == "/v1/models") {
        std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(st.model_name) +
                           "\",\"object\":\"model\",\"created\":" + std::to_string(st.created) +
                           ",\"owned_by\":\"iris\"}]}";
        send_response(fd, 200, "application/json", body);
        return;
    }
    if (req.path == "/v1/chat/completions") {
        if (req.method != "POST") {
            send_error_json(fd, 405, "method not allowed", "Allow: POST\r\n");
            return;
        }
        handle_chat(fd, st, req.body, conn_seq, headers_sent);
        return;
    }
    if (req.path == "/health" || req.path == "/v1/models") {
        send_error_json(fd, 405, "method not allowed", "Allow: GET\r\n");
        return;
    }
    send_error_json(fd, 404, "not found: " + req.path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "SERVE_ERROR handle_client: %s\n", e.what());
        if (!headers_sent) {
            static constexpr char kResp500[] =
                "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\n"
                "Content-Length: 38\r\nConnection: close\r\n\r\n"
                "{\"error\":{\"message\":\"internal error\"}}";
            write_all(fd, kResp500, sizeof(kResp500) - 1);
        }
    } catch (...) {
        std::fprintf(stderr, "SERVE_ERROR handle_client: unknown exception\n");
        if (!headers_sent) {
            static constexpr char kResp500[] =
                "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\n"
                "Content-Length: 38\r\nConnection: close\r\n\r\n"
                "{\"error\":{\"message\":\"internal error\"}}";
            write_all(fd, kResp500, sizeof(kResp500) - 1);
        }
    }
}

bool forbidden_port(int p) {
    return p == 8081 || p == 8082 || p == 4100 || p == 8005;
}

std::string derive_model_name(const std::string& path) {
    size_t slash = path.find_last_of('/');
    std::string base = (slash == std::string::npos) ? path : path.substr(slash + 1);
    size_t dot = base.find_last_of('.');
    if (dot != std::string::npos && dot > 0) base = base.substr(0, dot);
    return base.empty() ? "iris" : base;
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    std::string model_path, tokenizer_path, shader_dir = IRIS_SHADER_DIR;
    std::string host = "127.0.0.1";
    std::string alias;
    std::string reasoning_format = "deepseek";
    int port = DEFAULT_PORT;
    int max_seq = DEFAULT_MAX_SEQ;
    bool quiet = false;
    bool allow_prod_port = false;

    auto usage = []() {
        std::fprintf(stderr,
                     "usage: iris-serve --model <iris> [--tokenizer <tokenizer.json>] [--shaders <dir>]\n"
                     "                  [--host 127.0.0.1] [--port 18081] [--max-seq 8192]\n"
                     "                  [--alias <name>] [--reasoning-format deepseek|none] [--allow-prod-port] [--quiet]\n");
    };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "iris-serve: missing value for %s\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") model_path = next("--model");
        else if (a == "--tokenizer") tokenizer_path = next("--tokenizer");
        else if (a == "--shaders") shader_dir = next("--shaders");
        else if (a == "--host") host = next("--host");
        else if (a == "--port") {
            std::string ps = next("--port");
            char* end = nullptr;
            long v = std::strtol(ps.c_str(), &end, 10);
            if (end == ps.c_str() || *end != '\0' || v < 1 || v > 65535) {
                std::fprintf(stderr, "iris-serve: invalid --port '%s'\n", ps.c_str());
                return 2;
            }
            port = (int)v;
        } else if (a == "--max-seq") {
            std::string ms = next("--max-seq");
            char* end = nullptr;
            long v = std::strtol(ms.c_str(), &end, 10);
            if (end == ms.c_str() || *end != '\0' || v < 128 || v > 131072) {
                std::fprintf(stderr, "iris-serve: invalid --max-seq '%s'\n", ms.c_str());
                return 2;
            }
            max_seq = (int)v;
        } else if (a == "--alias") {
            alias = next("--alias");
            if (alias.empty()) {
                std::fprintf(stderr, "iris-serve: --alias must be non-empty\n");
                return 2;
            }
        } else if (a == "--reasoning-format") {
            std::string rf = lower_ascii(next("--reasoning-format"));
            if (rf == "deepseek" || rf == "ds" || rf == "auto" || rf == "on") {
                reasoning_format = "deepseek";
            } else if (rf == "none" || rf == "off" || rf == "raw" || rf == "false") {
                reasoning_format = "none";
            } else {
                std::fprintf(stderr,
                             "iris-serve: invalid --reasoning-format '%s' (use deepseek|none)\n",
                             rf.c_str());
                return 2;
            }
        } else if (a == "--allow-prod-port") allow_prod_port = true;
        else if (a == "--quiet") quiet = true;
        else {
            std::fprintf(stderr, "iris-serve: unknown arg: %s\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (model_path.empty()) {
        usage();
        return 2;
    }
    if (tokenizer_path.empty()) {
        std::fprintf(stderr, "iris-serve: --tokenizer is required\n");
        usage();
        return 2;
    }
    if (forbidden_port(port) && !(allow_prod_port && port == 8081)) {
        std::fprintf(stderr,
                     "iris-serve: refusing forbidden port %d (reserved for production services; use 18081)\n",
                     port);
        return 2;
    }
    // Opt-in IRIS_SERVE_MICROBATCH=1 (serve-only, default OFF): continuous
    // micro-batched decode with an explicit mutual-exclusion guard against
    // IRIS_SERVE_DFLASH=1 and cross-request prefix reuse.
    const bool serve_microbatch_env = env_on_greedy("IRIS_SERVE_MICROBATCH");
    int mb_req = 4;
    if (const char* e = std::getenv("IRIS_SERVE_MICROBATCH_MAX")) {
        char* endp = nullptr;
        long v = std::strtol(e, &endp, 10);
        if (endp != e && v >= 1 && v <= 4) mb_req = (int)v;
    }
    int mb_wait_ms = 10;
    if (const char* e = std::getenv("IRIS_SERVE_MICROBATCH_WAIT_MS")) {
        char* endp = nullptr;
        long v = std::strtol(e, &endp, 10);
        if (endp != e && v >= 0 && v <= 1000) mb_wait_ms = (int)v;
    }
    // Opt-in IRIS_SERVE_DFLASH=1 (serve-only, default OFF): imply the Wave10
    // DFlash/FAST flags before Model init, respecting any explicit env override
    // (including =0). iris-run is never touched.
    bool serve_dflash_env = env_on_greedy("IRIS_SERVE_DFLASH");
    const bool dflash_conflict = serve_microbatch_env &&
        (serve_dflash_env || env_on_greedy("IRIS_DFLASH"));
    if (dflash_conflict) {
        std::fprintf(stderr,
                     "IRIS_SERVE_MICROBATCH=1 conflicts with IRIS_SERVE_DFLASH=1/IRIS_DFLASH=1 "
                     "(mutually exclusive): micro-batch active, DFlash disabled\n");
        setenv("IRIS_SERVE_DFLASH", "0", 1);
        setenv("IRIS_DFLASH", "0", 1);
        setenv("IRIS_DFLASH_SPEC", "0", 1);
        serve_dflash_env = false;
        std::fflush(stderr);
    }
    // Opt-in IRIS_SERVE_PREFIX_SLOTS=N (serve-only, default 1 = exact legacy
    // single linear prefix-KV history). N>1 enables the multi-slot LRU
    // prefix-KV pool using N slots of the kv_k/kv_v arena. Mutually exclusive
    // with IRIS_SERVE_MICROBATCH=1 (multi-slot prefix reuse is disabled there;
    // micro-batch already runs with prefix_reuse=0).
    int prefix_slots_req = 1;
    if (const char* e = std::getenv("IRIS_SERVE_PREFIX_SLOTS")) {
        char* endp = nullptr;
        errno = 0;
        long v = std::strtol(e, &endp, 10);
        if (endp && endp != e && *endp == '\0' && errno == 0 && v >= 1 && v <= 8) {
            prefix_slots_req = (int)v;
        } else if (e[0] != '\0') {
            std::fprintf(stderr,
                         "IRIS_SERVE_PREFIX_SLOTS='%s' ignored (requires integer 1..8); keeping 1\n",
                         e);
        }
    }
    if (serve_microbatch_env && prefix_slots_req > 1) {
        std::fprintf(stderr,
                     "IRIS_SERVE_PREFIX_SLOTS=%d ignored: IRIS_SERVE_MICROBATCH=1 active "
                     "(multi-slot prefix reuse disabled; mutual exclusion)\n",
                     prefix_slots_req);
        prefix_slots_req = 1;
    }
    // Micro-batch decode uses small-T WMMA16 kernels; the prefetch variant is
    // bit-identical to the base WMMA16 selftest and improves B=2/B=4 aggregate
    // decode. Enable it by default for serve micro-batch only (explicit env wins;
    // iris-run is never affected).
    if (serve_microbatch_env && std::getenv("IRIS_USE_WMMA16_PREFETCH") == nullptr)
        setenv("IRIS_USE_WMMA16_PREFETCH", "1", 1);
    if (serve_dflash_env) {
        static const char* kImplied[] = {
            "IRIS_DFLASH", "IRIS_DFLASH_SPEC", "IRIS_DFLASH_FAST_CYCLE",
            "IRIS_FAST", "IRIS_FAST_PHASE_GATE",
        };
        std::string implied_list;
        for (const char* n : kImplied) {
            if (std::getenv(n) == nullptr) {
                setenv(n, "1", 1);
                if (!implied_list.empty()) implied_list += ",";
                implied_list += n;
            }
        }
        std::fprintf(stderr, "IRIS_SERVE_DFLASH=1 active (implied=[%s])\n", implied_list.c_str());
        std::fflush(stderr);
    }
    if (env_on_greedy("IRIS_DFLASH_SAMPLED")) {
        std::fprintf(stderr,
                     "IRIS_DFLASH_SAMPLED=1 active (temp>0 requests use lossless "
                     "Leviathan/Chen rejection sampling; repeat_penalty!=1 still falls back)\n");
        std::fflush(stderr);
    }
    if (env_on_greedy("IRIS_DFLASH_ADAPTIVE_NMAX")) {
        std::fprintf(stderr,
                     "IRIS_DFLASH_ADAPTIVE_NMAX=1 active (draft-side confidence gate m in {0,1..7}, "
                     "8-cycle EMA pre-lm_head cap nmax_ema in {2,4,7} + GPU fast-cycle margin gate, "
                     "target-lossless; IRIS_DFLASH_CONF_MIN=step,chain,bail defaults 0.20,0.08,0.12)\n");
        std::fflush(stderr);
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "iris-serve: invalid IPv4 --host '%s'\n", host.c_str());
        return 2;
    }

    try {
        Tokenizer tok;
        tok.load(tokenizer_path);
        auto t0 = std::chrono::steady_clock::now();
        VkCtx ctx;
        ctx.init(!quiet);
        Model model;
        model.ctx = &ctx;
        model.MAX_SEQ = (uint32_t)max_seq;
        if (serve_microbatch_env) model.kv_slots = mb_req;
        else model.kv_slots = prefix_slots_req; // arena holds one prefix slot per kv_slot
        model.load(model_path, shader_dir);
        model.prefix_reuse_enabled = !serve_microbatch_env;
        // Effective prefix-KV pool size after the KV-arena memory guard may have
        // clamped kv_slots (logged by Model::load). Floor at 1 = legacy path.
        int eff_prefix_slots = 1;
        if (!serve_microbatch_env) {
            eff_prefix_slots = std::min(prefix_slots_req, std::max(1, model.kv_slots));
            if (eff_prefix_slots > 1) {
                model.prefix_pool_slots = eff_prefix_slots;
                std::fprintf(stderr,
                             "IRIS_SERVE_PREFIX_SLOTS=%d active (effective_slots=%d "
                             "kv_arena_slots=%d prefix_reuse=1 multi_slot_lru=1 min_lcp=32)\n",
                             prefix_slots_req, eff_prefix_slots, model.kv_slots);
            } else {
                model.prefix_pool_slots = 1;
                if (prefix_slots_req > 1) {
                    std::fprintf(stderr,
                                 "IRIS_SERVE_PREFIX_SLOTS=%d fallback: effective_slots=1 "
                                 "(KV-arena memory guard clamped kv_slots=%d); legacy single-slot path\n",
                                 prefix_slots_req, model.kv_slots);
                }
            }
            std::fflush(stderr);
        }
        if (!serve_microbatch_env && model.fuzzy_prefix_enabled) {
            std::fprintf(stderr,
                         "IRIS_SERVE_FUZZY_PREFIX=1 active in serve (halo=%d tail=%d min_saved=%d slots=%d)\n",
                         model.fuzzy_prefix_halo, model.fuzzy_prefix_tail,
                         model.fuzzy_prefix_min_saved, model.prefix_pool_slots);
            std::fflush(stderr);
        } else if (serve_microbatch_env && env_on_greedy("IRIS_SERVE_FUZZY_PREFIX")) {
            std::fprintf(stderr,
                         "IRIS_SERVE_FUZZY_PREFIX=1 ignored: IRIS_SERVE_MICROBATCH=1 active (prefix reuse disabled)\n");
            std::fflush(stderr);
        }
        auto t1 = std::chrono::steady_clock::now();
        double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (lfd < 0) throw std::runtime_error("socket() failed: " + std::string(std::strerror(errno)));
        int one = 1;
        setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (::bind(lfd, (const sockaddr*)&addr, sizeof(addr)) != 0) {
            int e = errno;
            ::close(lfd);
            throw std::runtime_error("bind(" + host + ":" + std::to_string(port) + ") failed: " + std::strerror(e));
        }
        if (::listen(lfd, 128) != 0) {
            int e = errno;
            ::close(lfd);
            throw std::runtime_error("listen() failed: " + std::string(std::strerror(e)));
        }

        ServerState st;
        st.ctx = &ctx;
        st.model = &model;
        st.tok = &tok;
        st.model_name = alias.empty() ? derive_model_name(model_path) : alias;
        st.eos_ids = build_eos_ids(model.cfg, tok);
        st.reasoning_parse = (reasoning_format == "deepseek");
        st.reasoning_format = reasoning_format;
        st.max_seq = max_seq;
        st.created = now_epoch();
        st.dflash_flag = serve_dflash_env && (model.draft != nullptr);
        st.json_grammar_enabled = env_on_greedy("IRIS_SERVE_JSON_GRAMMAR") && !serve_microbatch_env;
        if (env_on_greedy("IRIS_SERVE_JSON_GRAMMAR") && serve_microbatch_env) {
            std::fprintf(stderr, "IRIS_SERVE_JSON_GRAMMAR ignored: incompatible with IRIS_SERVE_MICROBATCH=1\n");
            std::fflush(stderr);
        }
        if (st.json_grammar_enabled) {
            auto tg0 = std::chrono::steady_clock::now();
            st.json_vocab.build(tok, st.eos_ids);
            double tg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
            std::fprintf(stderr,
                         "IRIS_SERVE_JSON_GRAMMAR=1 active (vocab=%d open=%d close=%d ws=%zu dig=%zu str_spec=%zu build_ms=%.1f)\n",
                         st.json_vocab.vocab_size, st.json_vocab.channel_open_id, st.json_vocab.channel_close_id,
                         st.json_vocab.ws_tokens.size(), st.json_vocab.digits_only_tokens.size(),
                         st.json_vocab.str_special_tokens.size(), tg_ms);
            std::fflush(stderr);
        }
        st.microbatch_enabled = serve_microbatch_env;
        st.microbatch_max = 1;
        st.prefix_slots = serve_microbatch_env ? 0 : eff_prefix_slots;
        if (st.prefix_slots > 0) {
            st.prefix_slot_hits.assign((size_t)st.prefix_slots, 0);
            st.prefix_slot_misses.assign((size_t)st.prefix_slots, 0);
        }
        if (st.microbatch_enabled) {
            int eff = std::min(mb_req, std::max(1, model.kv_slots));
            st.microbatch_max = eff;
            st.microbatch_guard_fallback = (eff < mb_req);
            std::fprintf(stderr,
                         "IRIS_SERVE_MICROBATCH=1 active (requested_B=%d effective_B=%d wait_ms=%d "
                         "prefix_reuse=0 dflash=0 kv_arena_slots=%d)\n",
                         mb_req, eff, mb_wait_ms, model.kv_slots);
            if (st.microbatch_guard_fallback)
                std::fprintf(stderr,
                             "IRIS_SERVE_MICROBATCH fallback: effective_B=%d (KV-arena memory guard)\n", eff);
            std::fflush(stderr);
        }
        std::shared_ptr<MicroBatcher> batcher;
        if (st.microbatch_enabled) {
            batcher = std::make_shared<MicroBatcher>(&ctx, &model, &tok, &st, st.microbatch_max, mb_wait_ms);
            {
                std::lock_guard<std::mutex> blk(st.batcher_mtx);
                st.batcher = batcher;
            }
            batcher->start();
        }

        std::string eos_list;
        for (int32_t id : st.eos_ids) {
            if (!eos_list.empty()) eos_list += ",";
            eos_list += std::to_string(id);
        }
        std::fprintf(stderr, "SERVE_READY host=%s port=%d model=%s max_seq=%d load_ms=%.1f prefix_reuse=%d serve_dflash=%d microbatch=%d microbatch_max=%d prefix_slots=%d reasoning_format=%s eos_ids=%s\n",
                     host.c_str(), port, st.model_name.c_str(), max_seq, load_ms,
                     (int)model.prefix_reuse_enabled, (int)st.dflash_flag,
                     (int)st.microbatch_enabled, st.microbatch_max, st.prefix_slots,
                     st.reasoning_format.c_str(), eos_list.c_str());
        std::fflush(stderr);

        uint64_t conn_seq = 0;
        std::atomic<int> active_clients{0};
        std::mutex clients_mtx;
        std::condition_variable clients_cv;
        while (!g_stop) {
            pollfd pfd{lfd, POLLIN, 0};
            int pr = ::poll(&pfd, 1, 100);
            if (pr < 0) {
                if (errno == EINTR) continue;
                std::fprintf(stderr, "iris-serve: poll error: %s\n", std::strerror(errno));
                break;
            }
            if (pr == 0) continue;
            if (pfd.revents & POLLIN) {
                int cfd = ::accept(lfd, nullptr, nullptr);
                if (cfd < 0) {
                    if (errno == EINTR) continue;
                    std::fprintf(stderr, "iris-serve: accept error: %s\n", std::strerror(errno));
                    continue;
                }
                ++conn_seq;
                if (st.microbatch_enabled) {
                    static constexpr int kMaxActiveClients = 64;
                    if (active_clients.load() >= kMaxActiveClients) {
                        send_error_json(cfd, 503, "server busy: too many concurrent connections",
                                        "Retry-After: 1\r\n");
                        ::close(cfd);
                        continue;
                    }
                    ++active_clients;
                    std::thread([cfd, &st, conn_seq, &active_clients, &clients_mtx, &clients_cv]() {
                        try {
                            handle_client(cfd, st, conn_seq);
                        } catch (const std::exception& e) {
                            std::fprintf(stderr, "SERVE_ERROR client thread: %s\n", e.what());
                        } catch (...) {
                            std::fprintf(stderr, "SERVE_ERROR client thread: unknown exception\n");
                        }
                        ::close(cfd);
                        {
                            std::lock_guard<std::mutex> clk(clients_mtx);
                            --active_clients;
                            clients_cv.notify_all();
                        }
                    }).detach();
                } else {
                    handle_client(cfd, st, conn_seq);
                    ::close(cfd);
                }
            }
        }
        if (st.microbatch_enabled) {
            {
                std::lock_guard<std::mutex> blk(st.batcher_mtx);
                st.batcher.reset();
            }
            if (batcher) batcher->stop_and_join();
            // Wait until every client thread exits so ServerState/Model/VkCtx are never UAF'd.
            // Client sockets abort within <=500ms via g_stop checks in poll loops.
            std::unique_lock<std::mutex> clk(clients_mtx);
            clients_cv.wait(clk, [&]() { return active_clients.load() == 0; });
        }
        ::close(lfd);
        uint64_t sh_req = 0, sh_chat = 0, sh_hits = 0, sh_misses = 0;
        {
            std::lock_guard<std::mutex> lock(st.gen_mutex);
            sh_req = st.requests;
            sh_chat = st.chat_requests;
            sh_hits = st.prefix_kv_hits;
            sh_misses = st.prefix_kv_misses;
        }
        std::fprintf(stderr, "SERVE_SHUTDOWN requests=%llu chat_requests=%llu prefix_kv_hits=%llu prefix_kv_misses=%llu\n",
                     (unsigned long long)sh_req, (unsigned long long)sh_chat,
                     (unsigned long long)sh_hits, (unsigned long long)sh_misses);
        std::fflush(stderr);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "iris-serve ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
