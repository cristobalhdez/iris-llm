#include "itok.hpp"
#include "json.hpp"
#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <cstring>

namespace iris {

namespace {
inline void append_utf8(std::string& out, uint32_t cp) {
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
inline bool is_hex(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'); }
inline int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return c - 'A' + 10;
}
inline bool parse_byte_token(const std::string& t, uint8_t& out) {
    if (t.size() == 6 && t[0] == '<' && t[1] == '0' && t[2] == 'x' && t[5] == '>' &&
        is_hex(t[3]) && is_hex(t[4])) {
        out = (uint8_t)((hexval(t[3]) << 4) | hexval(t[4]));
        return true;
    }
    return false;
}
inline std::string merge_key(const std::string& a, const std::string& b) {
    std::string k;
    k.reserve(a.size() + 1 + b.size());
    k += a;
    k.push_back('\0');
    k += b;
    return k;
}
} // namespace

void Tokenizer::add_piece(const std::string& tok, int32_t id) {
    if (id < 0 || id >= (1 << 21)) throw std::runtime_error("tokenizer: invalid vocab id");
    size_t uid = (size_t)id;
    if (uid >= id_to_piece.size()) id_to_piece.resize(uid + 1);
    id_to_piece[uid] = tok;
}

void Tokenizer::load(const std::string& path) {
    std::string text = read_text_file(path);
    Json j = parse_json(text);
    const Json& model = j.at("model");
    if (model.get_string("type", "") != "BPE") throw std::runtime_error("tokenizer: expected BPE model");
    byte_fallback = model.get_bool("byte_fallback", true);
    fuse_unk = model.get_bool("fuse_unk", true);
    const Json& voc = model.at("vocab");
    vocab.reserve(voc.obj.size() * 2);
    for (auto& kv : voc.obj) {
        int64_t raw_id = kv.second.as_int();
        if (raw_id < 0 || raw_id >= (1LL << 21))
            throw std::runtime_error("tokenizer: invalid vocab id");
        int32_t id = (int32_t)raw_id;
        vocab.emplace(kv.first, id);
        add_piece(kv.first, id);
    }
    {
        const Json* unk = model.find("unk_token");
        if (unk && unk->is_string()) {
            auto it = vocab.find(unk->as_string());
            if (it != vocab.end()) unk_id = it->second;
        }
    }
    const Json& mg = model.at("merges");
    merge_rank.reserve(mg.arr.size() * 2);
    for (size_t i = 0; i < mg.arr.size(); ++i) {
        const Json& pair = mg.arr[i];
        std::string a, b;
        if (pair.is_array() && pair.arr.size() >= 2) {
            a = pair.arr[0].as_string();
            b = pair.arr[1].as_string();
        } else if (pair.is_string()) {
            std::string s = pair.as_string();
            auto sp = s.find(' ');
            if (sp == std::string::npos) continue;
            a = s.substr(0, sp);
            b = s.substr(sp + 1);
        } else continue;
        merge_rank.emplace(merge_key(a, b), (int32_t)i);
    }
    {
        const Json* at = j.find("added_tokens");
        if (at && at->is_array()) {
            for (const Json& t : at->arr) {
                Added a;
                a.content = t.get_string("content", "");
                int64_t raw_id = t.get_int("id", -1);
                if (a.content.empty() || raw_id < 0 || raw_id >= (1LL << 21)) continue;
                a.id = (int32_t)raw_id;
                added.push_back(a);
                add_piece(a.content, a.id);
                vocab.emplace(a.content, a.id);
            }
        }
        std::sort(added.begin(), added.end(), [](const Added& x, const Added& y) {
            if (x.content.size() != y.content.size()) return x.content.size() > y.content.size();
            return x.id < y.id;
        });
    }
    if (vocab.find("<bos>") != vocab.end()) bos_id = vocab["<bos>"];
    if (vocab.find("<eos>") != vocab.end()) eos_id = vocab["<eos>"];
}

std::vector<int32_t> Tokenizer::bpe_encode_segment(const std::string& normalized) const {
    // normalizer: replace ' ' with '▁' happens before this function (we normalize here to be safe too)
    std::string s;
    s.reserve(normalized.size() + 8);
    for (size_t i = 0; i < normalized.size(); ++i) {
        if (normalized[i] == ' ') s += "\xE2\x96\x81";
        else s.push_back(normalized[i]);
    }

    // initial symbols: unicode codepoints, with byte fallback for unknown codepoints
    std::vector<std::string> syms;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char)s[i];
        size_t len = 1;
        if (c < 0x80) len = 1;
        else if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > s.size()) len = s.size() - i;
        std::string cp = s.substr(i, len);
        if (vocab.find(cp) != vocab.end()) {
            syms.push_back(cp);
        } else if (byte_fallback) {
            for (size_t b = 0; b < len; ++b) {
                char buf[8];
                unsigned char ub = (unsigned char)cp[b];
                std::snprintf(buf, sizeof(buf), "<0x%02X>", (unsigned)ub);
                syms.push_back(std::string(buf));
            }
        } else {
            syms.push_back(cp); // unknown, mapped to unk at the end
        }
        i += len;
    }

    // BPE merges: repeatedly merge the lowest-rank adjacent pair (all occurrences)
    while (syms.size() > 1) {
        int best_rank = INT32_MAX;
        size_t best_i = 0;
        for (size_t k = 0; k + 1 < syms.size(); ++k) {
            auto it = merge_rank.find(merge_key(syms[k], syms[k + 1]));
            if (it != merge_rank.end() && it->second < best_rank) {
                best_rank = it->second;
                best_i = k;
            }
        }
        if (best_rank == INT32_MAX) break;
        std::string a = syms[best_i], b = syms[best_i + 1];
        std::vector<std::string> out;
        out.reserve(syms.size());
        size_t k = 0;
        while (k < syms.size()) {
            if (k + 1 < syms.size() && syms[k] == a && syms[k + 1] == b) {
                out.push_back(a + b);
                k += 2;
            } else {
                out.push_back(syms[k]);
                k += 1;
            }
        }
        syms.swap(out);
    }

    std::vector<int32_t> ids;
    ids.reserve(syms.size());
    for (auto& sym : syms) {
        auto it = vocab.find(sym);
        int32_t id = (it != vocab.end()) ? it->second : unk_id;
        if (fuse_unk && id == unk_id && !ids.empty() && ids.back() == unk_id) continue;
        ids.push_back(id);
    }
    return ids;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<int32_t> out;
    std::string segment;
    size_t i = 0;
    auto flush = [&]() {
        if (segment.empty()) return;
        auto ids = bpe_encode_segment(segment);
        out.insert(out.end(), ids.begin(), ids.end());
        segment.clear();
    };
    while (i < text.size()) {
        const Added* hit = nullptr;
        for (const auto& a : added) {
            if (a.content.size() <= text.size() - i && text.compare(i, a.content.size(), a.content) == 0) {
                hit = &a;
                break;
            }
        }
        if (hit) {
            flush();
            out.push_back(hit->id);
            i += hit->content.size();
        } else {
            segment.push_back(text[i]);
            ++i;
        }
    }
    flush();
    return out;
}

std::string Tokenizer::trim_copy(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace((unsigned char)s[b])) ++b;
    while (e > b && std::isspace((unsigned char)s[e - 1])) --e;
    return s.substr(b, e - b);
}

std::string Tokenizer::strip_thinking(const std::string& text) {
    // Mirrors chat_template.jinja strip_thinking: split on <channel|>, truncate each
    // segment at the first <|channel>, concatenate, and trim.
    const std::string open = "<|channel>";
    const std::string stop = "<channel|>";
    std::string out;
    size_t pos = 0;
    while (pos <= text.size()) {
        size_t end = text.find(stop, pos);
        size_t seg_len = (end == std::string::npos) ? (text.size() - pos) : (end - pos);
        std::string_view seg(text.data() + pos, seg_len);
        size_t cut = seg.find(open);
        if (cut != std::string_view::npos) seg = seg.substr(0, cut);
        out.append(seg.data(), seg.size());
        if (end == std::string::npos) break;
        pos = end + stop.size();
    }
    return trim_copy(out);
}

namespace {
std::string upper_ascii(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
    }
    return out;
}

std::vector<const std::pair<std::string, Json>*> sorted_object_entries(const Json& obj) {
    std::vector<const std::pair<std::string, Json>*> entries;
    if (!obj.is_object()) return entries;
    entries.reserve(obj.obj.size());
    for (const auto& kv : obj.obj) entries.push_back(&kv);
    std::sort(entries.begin(), entries.end(), [](const auto* a, const auto* b) {
        return a->first < b->first;
    });
    return entries;
}

std::string json_number_text(const Json& v) {
    double d = v.as_double();
    if (!std::isfinite(d)) return "null";
    if (std::floor(d) == d && std::fabs(d) <= 9007199254740992.0)
        return std::to_string((long long)d);
    char buf[64];
    auto r = std::to_chars(buf, buf + sizeof(buf), d);
    if (r.ec == std::errc()) return std::string(buf, (size_t)(r.ptr - buf));
    std::snprintf(buf, sizeof(buf), "%.17g", d);
    return buf;
}

// Mirrors chat_template.jinja macro format_argument(argument, escape_keys=True):
// strings are quoted with the model's <|"|> delimiter, object keys sorted by key,
// keys quoted with <|"|> only when escape_keys is true.
std::string format_argument(const Json& v, bool escape_keys) {
    switch (v.type) {
        case Json::Type::Null: return "null";
        case Json::Type::Bool: return v.b ? "true" : "false";
        case Json::Type::Number: return json_number_text(v);
        case Json::Type::String: return "<|\"|>" + v.str + "<|\"|>";
        case Json::Type::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += ",";
                out += format_argument(v.arr[i], escape_keys);
            }
            out += "]";
            return out;
        }
        case Json::Type::Object: {
            std::string out = "{";
            auto entries = sorted_object_entries(v);
            for (size_t i = 0; i < entries.size(); ++i) {
                if (i) out += ",";
                if (escape_keys) out += "<|\"|>" + entries[i]->first + "<|\"|>";
                else out += entries[i]->first;
                out += ":" + format_argument(entries[i]->second, escape_keys);
            }
            out += "}";
            return out;
        }
    }
    return "null";
}

bool is_standard_param_key(const std::string& key) {
    return key == "description" || key == "type" || key == "properties" ||
           key == "required" || key == "nullable";
}

std::string format_required_list(const Json& arr) {
    std::string out = "[";
    for (size_t i = 0; i < arr.arr.size(); ++i) {
        if (i) out += ",";
        const Json& item = arr.arr[i];
        out += "<|\"|>" + (item.is_string() ? item.str : "") + "<|\"|>";
    }
    out += "]";
    return out;
}

std::string format_type_arg_list(const Json& arr) {
    std::string out = "[";
    for (size_t i = 0; i < arr.arr.size(); ++i) {
        if (i) out += ",";
        if (arr.arr[i].is_string()) out += "<|\"|>" + upper_ascii(arr.arr[i].str) + "<|\"|>";
        else out += format_argument(arr.arr[i], true);
    }
    out += "]";
    return out;
}

// Mirrors chat_template.jinja macro format_parameters(properties, required, filter_keys).
std::string format_parameters(const Json& properties, bool filter_keys) {
    std::string out;
    bool found_first = false;
    auto entries = sorted_object_entries(properties);
    for (const auto* e : entries) {
        const std::string& key = e->first;
        const Json& value = e->second;
        if (!value.is_object()) continue;
        if (filter_keys && is_standard_param_key(key)) continue;
        bool add_comma = false;
        if (found_first) out += ",";
        found_first = true;
        out += key + ":{";
        const Json* desc = value.find("description");
        if (desc && desc->is_string() && !desc->str.empty()) {
            out += "description:<|\"|>" + desc->str + "<|\"|>";
            add_comma = true;
        }
        std::string type_upper = upper_ascii(value.get_string("type", ""));
        if (type_upper == "STRING") {
            const Json* en = value.find("enum");
            if (en && en->is_array() && !en->arr.empty()) {
                if (add_comma) out += ",";
                else add_comma = true;
                out += "enum:" + format_argument(*en, true);
            }
        } else if (type_upper == "ARRAY") {
            const Json* items = value.find("items");
            if (items && items->is_object() && !items->obj.empty()) {
                if (add_comma) out += ",";
                else add_comma = true;
                out += "items:{";
                bool first_item = false;
                for (const auto* ie : sorted_object_entries(*items)) {
                    const Json& iv = ie->second;
                    if (iv.is_null()) continue;
                    if (first_item) out += ",";
                    first_item = true;
                    if (ie->first == "properties") {
                        out += "properties:{";
                        if (iv.is_object()) {
                            out += format_parameters(iv, false);
                        }
                        out += "}";
                    } else if (ie->first == "required") {
                        if (iv.is_array()) out += "required:" + format_required_list(iv);
                        else out += "required:" + format_argument(iv, true);
                    } else if (ie->first == "type") {
                        if (iv.is_string()) out += "type:<|\"|>" + upper_ascii(iv.str) + "<|\"|>";
                        else if (iv.is_array()) out += "type:" + format_type_arg_list(iv);
                        else out += "type:" + format_argument(iv, true);
                    } else {
                        out += ie->first + ":" + format_argument(iv, true);
                    }
                }
                out += "}";
            }
        }
        const Json* nullable = value.find("nullable");
        if (nullable && nullable->is_bool() && nullable->b) {
            if (add_comma) out += ",";
            else add_comma = true;
            out += "nullable:true";
        }
        if (type_upper == "OBJECT") {
            const Json* props = value.find("properties");
            if (props && props->is_object()) {
                if (add_comma) out += ",";
                else add_comma = true;
                out += "properties:{" + format_parameters(*props, false) + "}";
            } else {
                if (add_comma) out += ",";
                else add_comma = true;
                out += "properties:{" + format_parameters(value, true) + "}";
            }
            const Json* req = value.find("required");
            if (req && req->is_array() && !req->arr.empty()) {
                if (add_comma) out += ",";
                else add_comma = true;
                out += "required:" + format_required_list(*req);
            }
        }
        if (add_comma) out += ",";
        else add_comma = true;
        out += "type:<|\"|>" + type_upper + "<|\"|>}";
    }
    return out;
}

// Mirrors format_function_declaration(tool_data):
// declaration:NAME{description:<|"|>DESC<|"|>,parameters:{properties:{...},required:[...],type:<|"|>OBJECT<|"|>}}
std::string format_function_declaration(const ToolDef& tool) {
    std::string out = "declaration:" + tool.name + "{description:<|\"|>" + tool.description + "<|\"|>";
    const Json& params = tool.parameters;
    if (params.is_object() && !params.obj.empty()) {
        out += ",parameters:{";
        bool first_field = true;
        auto sep = [&]() {
            if (!first_field) out += ",";
            first_field = false;
        };
        const Json* props = params.find("properties");
        if (props && props->is_object() && !props->obj.empty()) {
            sep();
            out += "properties:{" + format_parameters(*props, false) + "}";
        }
        const Json* req = params.find("required");
        if (req && req->is_array() && !req->arr.empty()) {
            sep();
            out += "required:" + format_required_list(*req);
        }
        const Json* type = params.find("type");
        if (type && type->is_string() && !type->str.empty()) {
            sep();
            out += "type:<|\"|>" + upper_ascii(type->str) + "<|\"|>";
        }
        out += "}";
    }
    out += "}";
    return out;
}

// Mirrors format_tool_response_block(name, response) for OpenAI role:"tool" content
// (string response => response:NAME{value:<|"|>CONTENT<|"|>}).
std::string format_tool_response_block(const std::string& name, const std::string& content) {
    return "<|tool_response>response:" + name + "{value:<|\"|>" + content + "<|\"|>}<tool_response|>";
}
} // namespace

std::string Tokenizer::render_chat(const std::vector<ChatMessage>& msgs, bool enable_thinking,
                                   bool add_generation_prompt, const std::vector<ToolDef>& tools,
                                   bool preserve_thinking) const {
    std::string out;
    out += "<bos>";
    size_t first = 0;
    bool first_is_sys = !msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer");
    // prev_message_type: 0=None, 1=Think, 2=Tool, 3=ToolCall, 4=ToolResponse
    int prev_type = 0;
    if (enable_thinking || !tools.empty() || first_is_sys) {
        out += "<|turn>system\n";
        if (enable_thinking) {
            out += "<|think|>\n";
            prev_type = 1;
        }
        if (first_is_sys) {
            out += trim_copy(msgs[0].content);
            first = 1;
        }
        if (!tools.empty()) {
            for (const auto& tool : tools) {
                out += "<|tool>";
                out += format_function_declaration(tool);
                out += "<tool|>";
            }
            prev_type = 2;
        }
        out += "<turn|>\n";
    }

    // Pre-scan: last user message index within loop_messages = msgs[first:].
    int last_user_idx = -1;
    for (size_t i = first; i < msgs.size(); ++i) {
        if (msgs[i].role == "user") last_user_idx = (int)(i - first);
    }

    std::vector<bool> consumed_tool(msgs.size(), false);
    std::string prev_non_tool_role;
    for (size_t i = first; i < msgs.size(); ++i) {
        const ChatMessage& m = msgs[i];
        if (m.role == "tool") {
            if (consumed_tool[i]) continue; // emitted by preceding assistant forward-scan
            prev_type = 0;
            out += "<|turn>user\n";
            out += format_tool_response_block(m.name.empty() ? "unknown" : m.name, m.content);
            out += "<turn|>\n";
            prev_non_tool_role = "tool";
            continue;
        }
        prev_type = 0; // template resets prev_message_type at every non-tool message
        std::string role = (m.role == "assistant" || m.role == "model") ? "model" : m.role;
        bool continue_same_model_turn = (role == "model" && prev_non_tool_role == "model");
        if (!continue_same_model_turn) out += "<|turn>" + role + "\n";

        int loop_index0 = (int)(i - first);
        bool has_tc = !m.tool_calls.empty();
        bool thinking_gate = (loop_index0 > last_user_idx) || (preserve_thinking && has_tc);
        if (!m.reasoning_content.empty() && thinking_gate) {
            out += "<|channel>thought\n" + m.reasoning_content + "\n<channel|>";
        }

        std::string captured_content;
        if (role == "model") captured_content = strip_thinking(m.content);
        else captured_content = trim_copy(m.content);

        // Assistant content precedes its tool calls in this template variant.
        if (role == "model" && has_tc) out += captured_content;

        bool tr_out_flag = false;
        if (has_tc) {
            for (const auto& tc : m.tool_calls) {
                Json args;
                bool parsed = false;
                try {
                    args = parse_json(tc.arguments.empty() ? std::string("{}") : tc.arguments);
                    parsed = args.is_object();
                } catch (const std::exception&) {
                    parsed = false;
                }
                if (!parsed) {
                    args = Json();
                    args.type = Json::Type::Object;
                }
                out += "<|tool_call>call:" + tc.name + "{";
                {
                    auto entries = sorted_object_entries(args);
                    for (size_t ai = 0; ai < entries.size(); ++ai) {
                        if (ai) out += ",";
                        out += entries[ai]->first + ":" + format_argument(entries[ai]->second, false);
                    }
                }
                out += "}<tool_call|>";
            }
            prev_type = 3;
            // Forward-scan consecutive role:"tool" messages following this assistant turn.
            for (size_t k = i + 1; k < msgs.size(); ++k) {
                if (msgs[k].role != "tool") break;
                const ChatMessage& follow = msgs[k];
                std::string tname = follow.name.empty() ? "unknown" : follow.name;
                if (!follow.tool_call_id.empty()) {
                    for (const auto& tc : m.tool_calls) {
                        if (tc.id == follow.tool_call_id) tname = tc.name;
                    }
                }
                out += format_tool_response_block(tname, follow.content);
                consumed_tool[k] = true;
                tr_out_flag = true;
                prev_type = 4;
            }
        }

        if (!(role == "model" && has_tc)) out += captured_content;
        bool has_content = !trim_copy(captured_content).empty() && !(role == "model" && has_tc);

        // Forward-scan next non-tool message role for continuation detection.
        bool next_found = false;
        std::string next_role;
        for (size_t j = i + 1; j < msgs.size(); ++j) {
            if (msgs[j].role != "tool") {
                next_found = true;
                next_role = msgs[j].role;
                break;
            }
        }
        bool continues_into_next = (role == "model" && next_found &&
                                    (next_role == "assistant" || next_role == "model") &&
                                    (!has_tc || tr_out_flag));
        if (prev_type == 3 && !tr_out_flag) {
            out += "<|tool_response>";
        } else if (continues_into_next) {
            // continuation of same model turn; no turn delimiter
        } else if (!(tr_out_flag && !has_content && !next_found)) {
            out += "<turn|>\n";
        }
        prev_non_tool_role = role;
    }
    if (add_generation_prompt) {
        if (prev_type != 4 && prev_type != 3) {
            out += "<|turn>model\n";
        } else if (prev_type == 4 && enable_thinking) {
            out += "<|channel>thought\n";
        }
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    std::string bytes;
    auto flush_bytes = [&]() {
        if (bytes.empty()) return;
        // Best-effort UTF-8 passthrough (already valid UTF-8 bytes from byte tokens)
        out += bytes;
        bytes.clear();
    };
    for (int32_t id : ids) {
        if (id < 0 || (size_t)id >= id_to_piece.size()) continue;
        const std::string& piece = id_to_piece[id];
        uint8_t b = 0;
        if (parse_byte_token(piece, b)) {
            bytes.push_back((char)b);
            continue;
        }
        flush_bytes();
        // Replace "▁" (U+2581) with ' '
        const std::string sp = "\xE2\x96\x81";
        size_t k = 0;
        while (k < piece.size()) {
            if (piece.compare(k, 3, sp) == 0) { out.push_back(' '); k += 3; }
            else { out.push_back(piece[k]); ++k; }
        }
    }
    flush_bytes();
    return out;
}

} // namespace iris
