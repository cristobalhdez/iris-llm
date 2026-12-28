#pragma once
// Minimal JSON parser (own implementation) for config.json, safetensors headers, tokenizer.json.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <charconv>
#include <cmath>
#include <string>
#include <vector>
#include <utility>
#include <stdexcept>
#include <unordered_map>

namespace iris {

struct Json {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    int64_t as_int() const {
        if (!std::isfinite(num) || num < -9223372036854775808.0 || num >= 9223372036854775808.0)
            throw std::runtime_error("json: integer out of int64 range");
        return (int64_t)std::llround(num);
    }
    double as_double() const { return num; }
    bool as_bool() const { return b; }
    const std::string& as_string() const { return str; }

    const Json* find(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        for (auto& kv : obj) if (kv.first == key) return &kv.second;
        return nullptr;
    }
    bool has(const std::string& key) const { return find(key) != nullptr; }
    const Json& at(const std::string& key) const {
        const Json* j = find(key);
        if (!j) throw std::runtime_error("json: missing key: " + key);
        return *j;
    }
    const Json& operator[](const std::string& key) const { return at(key); }
    int64_t get_int(const std::string& key, int64_t def) const {
        const Json* j = find(key);
        return (j && j->is_number()) ? j->as_int() : def;
    }
    double get_double(const std::string& key, double def) const {
        const Json* j = find(key);
        return (j && j->is_number()) ? j->as_double() : def;
    }
    bool get_bool(const std::string& key, bool def) const {
        const Json* j = find(key);
        return (j && j->is_bool()) ? j->as_bool() : def;
    }
    std::string get_string(const std::string& key, const std::string& def) const {
        const Json* j = find(key);
        return (j && j->is_string()) ? j->as_string() : def;
    }
};

class JsonParser {
public:
    JsonParser(const char* data, size_t len) : p_(data), end_(data + len) {}

    Json parse() {
        Json v = parse_value();
        skip();
        if (p_ != end_) fail("trailing characters");
        return v;
    }

private:
    const char* p_;
    const char* end_;
    int depth_ = 0;
    static constexpr int kMaxDepth = 64;

    struct DepthScope {
        int& d;
        explicit DepthScope(int& depth) : d(depth) { ++d; }
        ~DepthScope() { --d; }
    };

    [[noreturn]] void fail(const char* msg) const {
        throw std::runtime_error(std::string("json parse error: ") + msg);
    }
    void skip() {
        while (p_ < end_) {
            char c = *p_;
            if (c == ' ' || c == '\n' || c == '\r' || c == '\t') { ++p_; continue; }
            break;
        }
    }
    char peek() {
        skip();
        if (p_ >= end_) fail("unexpected end");
        return *p_;
    }
    void expect(char c) {
        skip();
        if (p_ >= end_ || *p_ != c) fail("unexpected character");
        ++p_;
    }
    Json parse_value() {
        char c = peek();
        switch (c) {
            case '{': return parse_object();
            case '[': return parse_array();
            case '"': { Json j; j.type = Json::Type::String; j.str = parse_string(); return j; }
            case 't': return parse_literal("true", Json::Type::Bool, true);
            case 'f': return parse_literal("false", Json::Type::Bool, false);
            case 'n': return parse_literal("null", Json::Type::Null, false);
            default:
                if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
                fail("invalid value");
        }
    }
    Json parse_literal(const char* lit, Json::Type t, bool b) {
        skip();
        for (const char* q = lit; *q; ++q) {
            if (p_ >= end_ || *p_ != *q) fail("bad literal");
            ++p_;
        }
        Json j; j.type = t; j.b = b; return j;
    }
    Json parse_number() {
        skip();
        const char* start = p_;
        if (p_ < end_ && *p_ == '-') ++p_;
        if (p_ >= end_) fail("incomplete number");
        if (*p_ == '0') {
            ++p_;
            if (p_ < end_ && *p_ >= '0' && *p_ <= '9') fail("leading zero in number");
        } else if (*p_ >= '1' && *p_ <= '9') {
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        } else {
            fail("invalid number");
        }
        if (p_ < end_ && *p_ == '.') {
            ++p_;
            if (p_ >= end_ || *p_ < '0' || *p_ > '9') fail("expected digit after decimal point");
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            if (p_ >= end_ || *p_ < '0' || *p_ > '9') fail("expected digit in exponent");
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        double val = 0.0;
        auto r = std::from_chars(start, p_, val);
        if (r.ec != std::errc() || r.ptr != p_ || !std::isfinite(val)) fail("number out of range");
        Json j; j.type = Json::Type::Number; j.num = val; return j;
    }
    static void append_utf8(std::string& out, uint32_t cp) {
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
        if (end_ - p_ < 4) fail("short \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = *p_++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else fail("bad hex");
        }
        return v;
    }
    std::string parse_string() {
        expect('"');
        std::string out;
        while (true) {
            if (p_ >= end_) fail("unterminated string");
            unsigned char c = (unsigned char)*p_++;
            if (c == '"') break;
            if (c == '\\') {
                if (p_ >= end_) fail("bad escape");
                char e = *p_++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (end_ - p_ < 2 || p_[0] != '\\' || p_[1] != 'u')
                                fail("lone high surrogate");
                            p_ += 2;
                            uint32_t lo = parse_hex4();
                            if (lo < 0xDC00 || lo > 0xDFFF)
                                fail("bad surrogate pair");
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            fail("lone low surrogate");
                        }
                        if (cp > 0x10FFFF) fail("codepoint out of range");
                        append_utf8(out, cp);
                        break;
                    }
                    default: fail("unknown escape");
                }
            } else {
                if (c < 0x20u) fail("unescaped control character in string");
                if (c < 0x80u) {
                    out.push_back((char)c);
                } else {
                    size_t len = 0;
                    uint32_t cp = 0;
                    if (c >= 0xC2 && c <= 0xDF) {
                        if (end_ - p_ < 1) fail("truncated UTF-8");
                        unsigned char c1 = (unsigned char)p_[0];
                        if ((c1 & 0xC0) != 0x80) fail("invalid UTF-8 continuation");
                        len = 1;
                    } else if (c >= 0xE0 && c <= 0xEF) {
                        if (end_ - p_ < 2) fail("truncated UTF-8");
                        unsigned char c1 = (unsigned char)p_[0];
                        unsigned char c2 = (unsigned char)p_[1];
                        if ((c1 & 0xC0) != 0x80 || (c2 & 0xC0) != 0x80) fail("invalid UTF-8 continuation");
                        cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(c1 & 0x3F) << 6) | (uint32_t)(c2 & 0x3F);
                        if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) fail("invalid UTF-8 codepoint");
                        len = 2;
                    } else if (c >= 0xF0 && c <= 0xF4) {
                        if (end_ - p_ < 3) fail("truncated UTF-8");
                        unsigned char c1 = (unsigned char)p_[0];
                        unsigned char c2 = (unsigned char)p_[1];
                        unsigned char c3 = (unsigned char)p_[2];
                        if ((c1 & 0xC0) != 0x80 || (c2 & 0xC0) != 0x80 || (c3 & 0xC0) != 0x80)
                            fail("invalid UTF-8 continuation");
                        cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(c1 & 0x3F) << 12) |
                             ((uint32_t)(c2 & 0x3F) << 6) | (uint32_t)(c3 & 0x3F);
                        if (cp < 0x10000 || cp > 0x10FFFF) fail("invalid UTF-8 codepoint");
                        len = 3;
                    } else {
                        fail("invalid UTF-8 lead byte");
                    }
                    out.push_back((char)c);
                    out.append(p_, len);
                    p_ += len;
                }
            }
        }
        return out;
    }
    Json parse_array() {
        DepthScope ds(depth_);
        if (depth_ > kMaxDepth) fail("nesting too deep");
        expect('[');
        Json j; j.type = Json::Type::Array;
        skip();
        if (peek() == ']') { ++p_; return j; }
        while (true) {
            j.arr.push_back(parse_value());
            char c = peek();
            if (c == ',') { ++p_; continue; }
            if (c == ']') { ++p_; break; }
            fail("expected , or ]");
        }
        return j;
    }
    Json parse_object() {
        DepthScope ds(depth_);
        if (depth_ > kMaxDepth) fail("nesting too deep");
        expect('{');
        Json j; j.type = Json::Type::Object;
        skip();
        if (peek() == '}') { ++p_; return j; }
        std::unordered_map<std::string, size_t> seen;
        while (true) {
            skip();
            std::string key = parse_string();
            expect(':');
            Json val = parse_value();
            if (j.obj.size() < 16 && seen.empty()) {
                bool replaced = false;
                for (auto& kv : j.obj) {
                    if (kv.first == key) { kv.second = std::move(val); replaced = true; break; }
                }
                if (!replaced) j.obj.emplace_back(std::move(key), std::move(val));
            } else {
                if (seen.empty()) {
                    seen.reserve(j.obj.size() * 2 + 16);
                    for (size_t idx = 0; idx < j.obj.size(); ++idx)
                        seen.emplace(j.obj[idx].first, idx);
                }
                auto [it, inserted] = seen.emplace(key, j.obj.size());
                if (inserted) j.obj.emplace_back(std::move(key), std::move(val));
                else j.obj[it->second].second = std::move(val);
            }
            char c = peek();
            if (c == ',') { ++p_; continue; }
            if (c == '}') { ++p_; break; }
            fail("expected , or }");
        }
        return j;
    }
};

inline Json parse_json(const char* data, size_t len) {
    JsonParser parser(data, len);
    return parser.parse();
}
inline Json parse_json(const std::string& s) { return parse_json(s.data(), s.size()); }

inline std::string read_text_file(const std::string& path) {
    struct FileGuard {
        FILE* f = nullptr;
        ~FileGuard() { if (f) std::fclose(f); }
    };
    FileGuard fg{std::fopen(path.c_str(), "rb")};
    if (!fg.f) throw std::runtime_error("cannot open " + path);
    std::string s;
    constexpr size_t kMaxFileBytes = 256ull << 20;
    if (std::fseek(fg.f, 0, SEEK_END) == 0) {
        long n = std::ftell(fg.f);
        if (n > (long)kMaxFileBytes) throw std::runtime_error("file exceeds size cap: " + path);
        if (n > 0 && std::fseek(fg.f, 0, SEEK_SET) == 0) {
            s.resize((size_t)n);
            size_t got = std::fread(s.data(), 1, (size_t)n, fg.f);
            if (std::ferror(fg.f)) throw std::runtime_error("cannot read " + path);
            s.resize(got);
            if (got == (size_t)n) return s;
            // Short read on EOF (e.g. sysfs reporting st_size=4096): continue loop in case more bytes exist.
        } else {
            if (std::fseek(fg.f, 0, SEEK_SET) != 0)
                throw std::runtime_error("cannot seek " + path);
        }
    }
    char buf[4096];
    for (;;) {
        size_t r = std::fread(buf, 1, sizeof(buf), fg.f);
        if (r > 0) {
            if (r > kMaxFileBytes - s.size()) throw std::runtime_error("file exceeds size cap: " + path);
            s.append(buf, r);
        }
        if (r < sizeof(buf)) {
            if (std::ferror(fg.f)) throw std::runtime_error("cannot read " + path);
            break;
        }
    }
    return s;
}

inline Json parse_json_file(const std::string& path) {
    std::string t = read_text_file(path);
    return parse_json(t);
}

} // namespace iris
