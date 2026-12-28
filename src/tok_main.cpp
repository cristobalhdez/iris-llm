// iris-tokenize: standalone tokenizer test/CLI.
// modes:
//   --tokenizer path --encode "text"           -> prints JSON array of ids
//   --tokenizer path --decode "id,id,..."      -> prints decoded text
//   --tokenizer path --encode-json in out      -> JSON array of strings -> JSON array of id arrays
//   --tokenizer path --decode-json in out      -> JSON array of id arrays -> JSON array of strings
#include "itok.hpp"
#include "json.hpp"
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace iris;

static std::string ids_to_json(const std::vector<int32_t>& ids) {
    std::string s = "[";
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(ids[i]);
    }
    s += "]";
    return s;
}
static std::string json_escape(const std::string& in) {
    std::string out = "\"";
    for (unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) { char buf[8]; std::snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf; }
                else out += (char)c;
        }
    }
    out += "\"";
    return out;
}
static std::string json_unescape_simple(const std::string& s) { return s; }
static std::string json_serialize_local(const Json& v) {
    switch (v.type) {
        case Json::Type::Null: return "null";
        case Json::Type::Bool: return v.b ? "true" : "false";
        case Json::Type::Number: {
            double d = v.as_double();
            if (std::floor(d) == d && std::fabs(d) <= 9.0e15) return std::to_string((long long)d);
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.15g", d);
            return buf;
        }
        case Json::Type::String: return json_escape(v.str);
        case Json::Type::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += ",";
                out += json_serialize_local(v.arr[i]);
            }
            return out + "]";
        }
        case Json::Type::Object: {
            std::string out = "{";
            for (size_t i = 0; i < v.obj.size(); ++i) {
                if (i) out += ",";
                out += json_escape(v.obj[i].first) + ":" + json_serialize_local(v.obj[i].second);
            }
            return out + "}";
        }
    }
    return "null";
}

int main(int argc, char** argv) {
    std::string tok_path, mode, arg1, arg2;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--tokenizer" && i + 1 < argc) tok_path = argv[++i];
        else if (a == "--encode" && i + 1 < argc) { mode = "encode"; arg1 = argv[++i]; }
        else if (a == "--decode" && i + 1 < argc) { mode = "decode"; arg1 = argv[++i]; }
        else if (a == "--encode-json" && i + 2 < argc) { mode = "encode-json"; arg1 = argv[++i]; arg2 = argv[++i]; }
        else if (a == "--decode-json" && i + 2 < argc) { mode = "decode-json"; arg1 = argv[++i]; arg2 = argv[++i]; }
        else if (a == "--render-chat-json" && i + 2 < argc) { mode = "render-chat-json"; arg1 = argv[++i]; arg2 = argv[++i]; }
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (tok_path.empty() || mode.empty()) {
        std::fprintf(stderr, "usage: iris-tokenize --tokenizer tokenizer.json --encode text | --decode ids | --encode-json in out | --decode-json in out\n");
        return 2;
    }
    try {
        Tokenizer tok;
        tok.load(tok_path);
        if (mode == "encode") {
            auto ids = tok.encode(arg1);
            std::printf("%s\n", ids_to_json(ids).c_str());
        } else if (mode == "decode") {
            std::vector<int32_t> ids;
            size_t i = 0;
            while (i < arg1.size()) {
                while (i < arg1.size() && (arg1[i] == ',' || arg1[i] == ' ')) ++i;
                if (i >= arg1.size()) break;
                size_t j = i;
                while (j < arg1.size() && arg1[j] >= '0' && arg1[j] <= '9') ++j;
                ids.push_back((int32_t)std::atoi(arg1.substr(i, j - i).c_str()));
                i = j;
            }
            auto s = tok.decode(ids);
            std::fwrite(s.data(), 1, s.size(), stdout);
            std::printf("\n");
        } else if (mode == "encode-json") {
            std::string text = read_text_file(arg1);
            Json j = parse_json(text);
            std::string out = "[";
            for (size_t k = 0; k < j.arr.size(); ++k) {
                auto ids = tok.encode(j.arr[k].as_string());
                if (k) out += ",";
                out += ids_to_json(ids);
            }
            out += "]";
            FILE* f = std::fopen(arg2.c_str(), "wb");
            std::fwrite(out.data(), 1, out.size(), f);
            std::fclose(f);
        } else if (mode == "decode-json") {
            std::string text = read_text_file(arg1);
            Json j = parse_json(text);
            std::string out = "[";
            for (size_t k = 0; k < j.arr.size(); ++k) {
                std::vector<int32_t> ids;
                for (auto& v : j.arr[k].arr) ids.push_back((int32_t)v.as_int());
                auto s = tok.decode(ids);
                if (k) out += ",";
                out += json_escape(s);
            }
            out += "]";
            FILE* f = std::fopen(arg2.c_str(), "wb");
            std::fwrite(out.data(), 1, out.size(), f);
            std::fclose(f);
        } else if (mode == "render-chat-json") {
            std::string text = read_text_file(arg1);
            Json j = parse_json(text);
            std::string out = "[";
            for (size_t k = 0; k < j.arr.size(); ++k) {
                const Json& item = j.arr[k];
                std::vector<ChatMessage> msgs;
                const Json* ml = item.find("messages");
                if (ml && ml->is_array()) {
                    for (const Json& m : ml->arr) {
                        ChatMessage cm;
                        cm.role = m.get_string("role", "user");
                        const Json* c = m.find("content");
                        if (c && c->is_string()) cm.content = c->as_string();
                        cm.tool_call_id = m.get_string("tool_call_id", "");
                        cm.name = m.get_string("name", "");
                        const Json* rc = m.find("reasoning_content");
                        if (rc && rc->is_string()) cm.reasoning_content = rc->as_string();
                        else if (const Json* rs = m.find("reasoning"); rs && rs->is_string())
                            cm.reasoning_content = rs->as_string();
                        if (const Json* tcs = m.find("tool_calls"); tcs && tcs->is_array()) {
                            for (const Json& tc : tcs->arr) {
                                ToolCall out;
                                out.id = tc.get_string("id", "");
                                const Json* fn = tc.find("function");
                                if (fn && fn->is_object()) {
                                    out.name = fn->get_string("name", "");
                                    const Json* args = fn->find("arguments");
                                    if (args && args->is_string()) out.arguments = args->as_string();
                                    else if (args && args->is_object()) out.arguments = json_serialize_local(*args);
                                }
                                cm.tool_calls.push_back(std::move(out));
                            }
                        }
                        msgs.push_back(std::move(cm));
                    }
                }
                std::vector<ToolDef> tools;
                if (const Json* tl = item.find("tools"); tl && tl->is_array()) {
                    for (const Json& t : tl->arr) {
                        const Json* fn = t.find("function");
                        if (!fn || !fn->is_object()) continue;
                        ToolDef td;
                        td.name = fn->get_string("name", "");
                        td.description = fn->get_string("description", "");
                        if (const Json* params = fn->find("parameters"); params && params->is_object())
                            td.parameters = *params;
                        tools.push_back(std::move(td));
                    }
                }
                bool think = item.get_bool("enable_thinking", false);
                bool preserve = item.get_bool("preserve_thinking", false);
                if (k) out += ",";
                out += json_escape(tok.render_chat(msgs, think, true, tools, preserve));
            }
            out += "]";
            FILE* f = std::fopen(arg2.c_str(), "wb");
            std::fwrite(out.data(), 1, out.size(), f);
            std::fclose(f);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
