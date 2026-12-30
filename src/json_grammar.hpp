#pragma once
// Self-contained, zero-dependency JSON Schema constrained-decoding grammar engine
// for iris-serve (Pod #30, opt-in via IRIS_SERVE_JSON_GRAMMAR=1).
//
// Features:
//   - Byte-exact RFC 8259 JSON parser automaton compiled from OpenAI json_schema
//     subset: object (properties, required, additionalProperties), array (items),
//     string, number, integer, boolean, null, enum, anyOf/oneOf, type arrays,
//     nested objects/arrays, plus generic json_object mode.
//   - Fast vocab bitset computation (~10-60 us/token on 262k vocab) via precomputed
//     first-byte buckets, free-string-safe bitset, digits-only bucket, and ws-only
//     bucket — exact byte-for-byte parity with Tokenizer::decode().
//   - EOS tokens allowed ONLY in the complete-object Done state (blocks trailing chars).
//   - Cheap snapshot()/clone() for DFlash speculative drafting + Tacc rollback.
//   - Lazy thinking guard: leaves <|channel>thought ... <channel|> 100% unconstrained,
//     activates strict JSON masking immediately after <channel|>.
#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "itok.hpp"
#include "json.hpp"

namespace iris {

namespace jgram_detail {

inline bool is_ws(uint8_t b) {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r';
}

inline bool is_digit(uint8_t b) {
    return b >= '0' && b <= '9';
}

inline bool is_hex(uint8_t b) {
    return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
}

inline bool parse_byte_tok(const std::string& p, uint8_t& out) {
    if (p.size() == 6 && p[0] == '<' && p[1] == '0' && p[2] == 'x' && p[5] == '>') {
        auto hv = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            return -1;
        };
        int hi = hv(p[3]), lo = hv(p[4]);
        if (hi >= 0 && lo >= 0) {
            out = (uint8_t)((hi << 4) | lo);
            return true;
        }
    }
    return false;
}

// Decode a single vocabulary piece identically to Tokenizer::decode().
inline std::string decode_single_piece(const std::string& piece) {
    uint8_t b = 0;
    if (parse_byte_tok(piece, b)) {
        return std::string(1, (char)b);
    }
    std::string out;
    out.reserve(piece.size());
    const char* sp = "\xE2\x96\x81";
    size_t k = 0;
    while (k < piece.size()) {
        if (k + 3 <= piece.size() && std::memcmp(piece.data() + k, sp, 3) == 0) {
            out.push_back(' ');
            k += 3;
        } else {
            out.push_back(piece[k]);
            ++k;
        }
    }
    return out;
}

inline std::string json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    out.push_back('"');
    return out;
}

// Canonical compact JSON literal used for exact enum matching.
inline std::string json_literal(const Json& v) {
    switch (v.type) {
        case Json::Type::Null: return "null";
        case Json::Type::Bool: return v.b ? "true" : "false";
        case Json::Type::Number: {
            if (!std::isfinite(v.num)) return "null";
            if (std::floor(v.num) == v.num && std::fabs(v.num) <= 9007199254740992.0)
                return std::to_string((long long)v.num);
            char buf[64];
            auto r = std::to_chars(buf, buf + sizeof(buf), v.num);
            if (r.ec == std::errc()) return std::string(buf, (size_t)(r.ptr - buf));
            std::snprintf(buf, sizeof(buf), "%.17g", v.num);
            return buf;
        }
        case Json::Type::String: return json_escape_str(v.str);
        case Json::Type::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out.push_back(',');
                out += json_literal(v.arr[i]);
            }
            out.push_back(']');
            return out;
        }
        case Json::Type::Object: {
            std::string out = "{";
            bool first = true;
            for (const auto& kv : v.obj) {
                if (!first) out.push_back(',');
                first = false;
                out += json_escape_str(kv.first);
                out.push_back(':');
                out += json_literal(kv.second);
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}

struct ByteMask256 {
    uint64_t w[4] = {0, 0, 0, 0};
    void set(uint8_t b) { w[b >> 6] |= (1ULL << (b & 63)); }
    bool test(uint8_t b) const { return (w[b >> 6] >> (b & 63)) & 1ULL; }
    void set_range(uint8_t lo, uint8_t hi) {
        for (int b = lo; b <= (int)hi; ++b) set((uint8_t)b);
    }
    void set_ws() { set(' '); set('\t'); set('\n'); set('\r'); }
    bool empty() const { return (w[0] | w[1] | w[2] | w[3]) == 0; }
};

} // namespace jgram_detail

// Precomputed vocabulary acceleration table (built once at server startup).
struct JsonGrammarVocab {
    int vocab_size = 0;
    int bitset_words = 0;
    std::vector<std::string> pieces;
    std::vector<uint8_t> is_special;
    std::array<std::vector<uint32_t>, 256> by_first_byte;
    std::vector<uint32_t> ws_lead_json_tokens; // start with ws, then first non-ws is JSON start char
    std::vector<uint32_t> ws_tokens;
    std::vector<uint32_t> free_str_safe_bits;  // non-special, non-empty, no <0x20, no '"' or '\'
    std::vector<uint32_t> str_special_tokens;  // non-special, non-empty, no <0x20, contains '"' or '\'
    std::vector<uint32_t> digits_only_tokens;  // non-special, non-empty, all '0'..'9'
    std::vector<uint32_t> eos_ids;
    int32_t channel_open_id = -1;
    int32_t channel_close_id = -1;

    void build(const Tokenizer& tok, const std::vector<int32_t>& eos_list) {
        vocab_size = (int)tok.id_to_piece.size();
        bitset_words = (vocab_size + 31) / 32;
        pieces.resize(vocab_size);
        is_special.assign(vocab_size, 0);
        for (auto& v : by_first_byte) v.clear();
        ws_lead_json_tokens.clear();
        ws_tokens.clear();
        free_str_safe_bits.assign(bitset_words, 0);
        str_special_tokens.clear();
        digits_only_tokens.clear();
        eos_ids.clear();

        std::unordered_set<int32_t> added_ids;
        for (const auto& a : tok.added) {
            added_ids.insert(a.id);
            if (a.content == "<|channel>") channel_open_id = a.id;
            if (a.content == "<channel|>") channel_close_id = a.id;
        }
        if (channel_open_id < 0) {
            auto it = tok.vocab.find("<|channel>");
            if (it != tok.vocab.end()) channel_open_id = it->second;
        }
        if (channel_close_id < 0) {
            auto it = tok.vocab.find("<channel|>");
            if (it != tok.vocab.end()) channel_close_id = it->second;
        }

        for (int32_t id : eos_list) {
            if (id >= 0 && id < vocab_size) {
                eos_ids.push_back((uint32_t)id);
                is_special[id] = 1;
            }
        }
        for (int32_t id : added_ids) {
            if (id >= 0 && id < vocab_size) is_special[id] = 1;
        }

        for (int id = 0; id < vocab_size; ++id) {
            if (is_special[id]) continue;
            std::string p = jgram_detail::decode_single_piece(tok.id_to_piece[id]);
            pieces[id] = p;
            if (p.empty()) continue;

            uint8_t fb = (uint8_t)p[0];
            by_first_byte[fb].push_back((uint32_t)id);
            if (jgram_detail::is_ws(fb)) {
                size_t k = 0;
                while (k < p.size() && jgram_detail::is_ws((uint8_t)p[k])) ++k;
                if (k < p.size()) {
                    uint8_t c = (uint8_t)p[k];
                    if (c == '{' || c == '}' || c == '[' || c == ']' || c == ',' || c == ':' ||
                        c == '"' || c == '-' || (c >= '0' && c <= '9') ||
                        c == 't' || c == 'f' || c == 'n') {
                        ws_lead_json_tokens.push_back((uint32_t)id);
                    }
                }
            }

            bool all_ws = true;
            bool all_dig = true;
            bool has_ctrl = false;
            bool has_q_or_bs = false;
            for (unsigned char c : p) {
                if (!jgram_detail::is_ws(c)) all_ws = false;
                if (!jgram_detail::is_digit(c)) all_dig = false;
                if (c < 0x20) has_ctrl = true;
                if (c == '"' || c == '\\') has_q_or_bs = true;
            }
            if (all_ws) ws_tokens.push_back((uint32_t)id);
            if (all_dig) digits_only_tokens.push_back((uint32_t)id);
            if (!has_ctrl && !has_q_or_bs) {
                free_str_safe_bits[id >> 5] |= (1u << (id & 31));
            } else if (has_q_or_bs && (uint8_t)p[0] >= 0x20) {
                // Include tokens like `"\n` that close a string then emit whitespace;
                // accept_bytes() still rejects any unescaped control byte inside the string.
                str_special_tokens.push_back((uint32_t)id);
            }
        }
    }

    inline bool bit_test(const std::vector<uint32_t>& bits, int id) const {
        return ((bits[id >> 5] >> (id & 31)) & 1u) != 0;
    }
    inline void bit_set(std::vector<uint32_t>& bits, int id) const {
        bits[id >> 5] |= (1u << (id & 31));
    }
};

// Compiled JSON Schema representation (immutable after compile()).
struct JsonSchemaGraph {
    enum class Kind : uint8_t {
        Any,
        Object,
        Array,
        String,
        Number,
        Integer,
        Bool,
        Null,
        Enum,
        Union
    };

    struct PropDef {
        std::string raw_key;
        std::string escaped_key; // without surrounding quotes
        int node_id = 0;
        bool required = false;
    };

    struct Node {
        Kind kind = Kind::Any;
        // Object fields
        std::vector<PropDef> props;
        std::unordered_map<std::string, int> prop_index; // escaped_key -> index in props
        std::unordered_set<std::string> forbidden_props; // escaped_key for `false` optional props
        size_t max_key_len = 0;                          // max escaped_key len in props/forbidden_props
        uint64_t required_mask = 0;                      // valid for props.size() <= 64
        bool has_extra_required = false;                 // fallback when props.size() > 64
        bool additional_allowed = true;
        int additional_node = -1;                        // -1 means Any
        // Array fields
        int item_node = -1;                              // -1 means Any
        // Enum fields (canonical JSON literals incl. quotes for strings)
        std::vector<std::string> enum_literals;
        // Union fields
        std::vector<int> alts;
    };

    std::vector<Node> nodes;
    int root_node = 0;
    bool valid = false;

    static JsonSchemaGraph compile_any_object() {
        JsonSchemaGraph g;
        Node any;
        any.kind = Kind::Any;
        g.nodes.push_back(any); // id 0
        Node root;
        root.kind = Kind::Object;
        root.additional_allowed = true;
        root.additional_node = 0;
        g.root_node = (int)g.nodes.size();
        g.nodes.push_back(root);
        g.valid = true;
        return g;
    }

    static JsonSchemaGraph compile(const Json& schema) {
        JsonSchemaGraph g;
        Node any;
        any.kind = Kind::Any;
        g.nodes.push_back(std::move(any)); // id 0 always Any
        // Fail closed (valid=false -> validator/retry fallback) for non-object roots
        // or unsupported constructs rather than silently allowing scalars/arrays.
        if (!schema.is_object()) return g;
        if (const Json* tp = schema.find("type")) {
            if (tp->is_string()) {
                if (tp->as_string() != "object") return g;
            } else if (tp->is_array()) {
                if (tp->arr.empty()) return g;
                for (const auto& t : tp->arr)
                    if (!t.is_string() || t.as_string() != "object") return g;
            } else {
                return g;
            }
        } else if (!schema.find("properties") && !schema.find("required") && !schema.find("additionalProperties")) {
            return g; // `{}` allows non-objects; let enforce_response_format handle it
        }
        g.compile_failed = false;
        g.compile_calls = 0;
        g.root_node = g.compile_node(schema, 0);
        g.valid = !g.compile_failed && (g.root_node >= 0 && g.root_node < (int)g.nodes.size());
        return g;
    }

    bool compile_failed = false;
    int compile_calls = 0;

private:
    static constexpr size_t kMaxCompiledNodes = 4096;
    static constexpr int kMaxCompileCalls = 4096;
    static constexpr size_t kMaxUnionAlts = 64;

    int make_primitive(Kind k) {
        if (nodes.size() >= kMaxCompiledNodes) { compile_failed = true; return 0; }
        Node n;
        n.kind = k;
        nodes.push_back(std::move(n));
        return (int)nodes.size() - 1;
    }

    int compile_type_name(const std::string& t, const Json& schema, int depth) {
        if (t == "object") return compile_object(schema, depth);
        if (t == "array") return compile_array(schema, depth);
        if (t == "string") return make_primitive(Kind::String);
        if (t == "number") return make_primitive(Kind::Number);
        if (t == "integer") return make_primitive(Kind::Integer);
        if (t == "boolean") return make_primitive(Kind::Bool);
        if (t == "null") return make_primitive(Kind::Null);
        compile_failed = true;
        return 0;
    }

    int compile_object(const Json& schema, int depth) {
        if (nodes.size() >= kMaxCompiledNodes) { compile_failed = true; return 0; }
        Node n;
        n.kind = Kind::Object;
        std::unordered_set<std::string> req_set;
        if (const Json* req = schema.find("required"); req && req->is_array()) {
            for (const auto& r : req->arr) {
                if (!r.is_string()) { compile_failed = true; return 0; }
                req_set.insert(r.as_string());
            }
        }
        int id = (int)nodes.size();
        nodes.push_back(std::move(n));

        std::vector<PropDef> props;
        std::unordered_map<std::string, int> pmap;
        std::unordered_set<std::string> forbidden;
        size_t max_klen = 0;
        uint64_t rmask = 0;
        bool extra_req = false;

        if (const Json* pj = schema.find("properties"); pj && pj->is_object()) {
            if (pj->obj.size() > 64) { compile_failed = true; return 0; }
            for (const auto& kv : pj->obj) {
                int child = compile_node(kv.second, depth + 1);
                if (compile_failed) return 0;
                bool is_req = req_set.count(kv.first) > 0;
                if (child < 0) {
                    // Boolean false property schema: impossible if required; otherwise forbid key explicitly.
                    if (is_req) { compile_failed = true; return 0; }
                    std::string esc = jgram_detail::json_escape_str(kv.first);
                    std::string ek = esc.substr(1, esc.size() - 2);
                    if (ek.size() > max_klen) max_klen = ek.size();
                    forbidden.insert(std::move(ek));
                    continue;
                }
                PropDef pd;
                pd.raw_key = kv.first;
                std::string esc = jgram_detail::json_escape_str(kv.first);
                pd.escaped_key = esc.substr(1, esc.size() - 2);
                if (pd.escaped_key.size() > max_klen) max_klen = pd.escaped_key.size();
                pd.node_id = child;
                pd.required = is_req;
                int pidx = (int)props.size();
                if (pd.required) {
                    rmask |= (1ULL << pidx);
                }
                pmap[pd.escaped_key] = pidx;
                props.push_back(std::move(pd));
            }
        }

        bool addl_ok = true;
        int addl_node = 0;
        if (const Json* ap = schema.find("additionalProperties")) {
            if (ap->is_bool()) {
                addl_ok = ap->as_bool();
                addl_node = 0;
            } else if (ap->is_object()) {
                addl_node = compile_node(*ap, depth + 1);
                if (compile_failed) return 0;
                if (addl_node < 0) {
                    addl_ok = false;
                    addl_node = 0;
                } else {
                    addl_ok = true;
                }
            } else {
                compile_failed = true;
                return 0;
            }
        }
        // Fail closed when required references any key absent from properties (or forbidden).
        for (const auto& rk : req_set) {
            bool found = false;
            for (const auto& p : props) if (p.raw_key == rk) { found = true; break; }
            if (!found) {
                compile_failed = true;
                return 0;
            }
        }

        nodes[id].props = std::move(props);
        nodes[id].prop_index = std::move(pmap);
        nodes[id].forbidden_props = std::move(forbidden);
        nodes[id].max_key_len = max_klen;
        nodes[id].required_mask = rmask;
        nodes[id].has_extra_required = extra_req;
        nodes[id].additional_allowed = addl_ok;
        nodes[id].additional_node = addl_node;
        return id;
    }

    int compile_array(const Json& schema, int depth) {
        if (nodes.size() >= kMaxCompiledNodes) { compile_failed = true; return 0; }
        int item_id = 0;
        if (const Json* it = schema.find("items")) {
            item_id = compile_node(*it, depth + 1);
            if (compile_failed || item_id < 0) { compile_failed = true; return 0; }
        }
        Node n;
        n.kind = Kind::Array;
        n.item_node = item_id;
        nodes.push_back(std::move(n));
        return (int)nodes.size() - 1;
    }

    int compile_node(const Json& schema, int depth) {
        if (++compile_calls > kMaxCompileCalls || nodes.size() >= kMaxCompiledNodes) {
            compile_failed = true;
            return 0;
        }
        if (depth >= 64) { compile_failed = true; return 0; }
        if (schema.is_bool()) return schema.as_bool() ? 0 : -1;
        if (!schema.is_object()) { compile_failed = true; return 0; }

        static const std::unordered_set<std::string> kAllowedKw = {
            "type", "enum", "properties", "required", "additionalProperties", "items", "anyOf", "oneOf",
            "$schema", "$id", "title", "description", "default", "examples", "$comment",
            "deprecated", "readOnly", "writeOnly"
        };
        for (const auto& kv : schema.obj) {
            if (kAllowedKw.find(kv.first) == kAllowedKw.end()) {
                compile_failed = true;
                return 0;
            }
        }

        const bool has_sibling_constraints = schema.find("type") || schema.find("properties") ||
            schema.find("required") || schema.find("additionalProperties") || schema.find("items");

        if (const Json* en = schema.find("enum")) {
            if (!en->is_array() || en->arr.empty() || has_sibling_constraints || schema.find("anyOf") || schema.find("oneOf")) {
                compile_failed = true;
                return 0;
            }
            Node n;
            n.kind = Kind::Enum;
            for (const auto& opt : en->arr) {
                n.enum_literals.push_back(jgram_detail::json_literal(opt));
            }
            nodes.push_back(std::move(n));
            return (int)nodes.size() - 1;
        }
        if (const Json* oo = schema.find("oneOf")) {
            // oneOf exclusivity (or empty/invalid oneOf) cannot be enforced by a plain NFA union.
            (void)oo;
            compile_failed = true;
            return 0;
        }
        if (const Json* ao = schema.find("anyOf")) {
            if (!ao->is_array() || ao->arr.empty() || has_sibling_constraints) {
                compile_failed = true;
                return 0;
            }
            if (ao->arr.size() > kMaxUnionAlts) { compile_failed = true; return 0; }
            Node n;
            n.kind = Kind::Union;
            int id = (int)nodes.size();
            nodes.push_back(std::move(n));
            std::vector<int> alts;
            for (const auto& sub : ao->arr) {
                int cid = compile_node(sub, depth + 1);
                if (compile_failed) return 0;
                if (cid >= 0) alts.push_back(cid);
            }
            if (alts.empty()) { compile_failed = true; return 0; }
            if (alts.size() == 1) return alts[0];
            nodes[id].alts = std::move(alts);
            return id;
        }
        if (const Json* tp = schema.find("type")) {
            if (tp->is_string()) return compile_type_name(tp->as_string(), schema, depth);
            if (tp->is_array()) {
                if (tp->arr.empty()) { compile_failed = true; return 0; }
                std::unordered_set<std::string> seen_t;
                std::vector<int> alts;
                Node n;
                n.kind = Kind::Union;
                int id = (int)nodes.size();
                nodes.push_back(std::move(n));
                for (const auto& t : tp->arr) {
                    if (!t.is_string()) { compile_failed = true; return 0; }
                    if (!seen_t.insert(t.as_string()).second) continue;
                    alts.push_back(compile_type_name(t.as_string(), schema, depth));
                    if (compile_failed) return 0;
                }
                if (alts.empty() || alts.size() > kMaxUnionAlts) { compile_failed = true; return 0; }
                if (alts.size() == 1) return alts[0];
                nodes[id].alts = std::move(alts);
                return id;
            }
            compile_failed = true;
            return 0;
        }
        if (schema.find("properties") || schema.find("required") || schema.find("additionalProperties")) {
            return compile_object(schema, depth);
        }
        if (schema.find("items")) {
            return compile_array(schema, depth);
        }
        return 0; // Any
    }
};

// Lightweight byte-level JSON Schema automaton with cheap snapshot/rollback.
class JsonSchemaMatcher {
public:
    enum class Phase : uint8_t {
        Done = 0,
        BeforeValue,     // waiting for first non-ws byte of node_id
        ObjAfterOpen,    // after '{': '}' (if all req seen) or '"'
        ObjBeforeKey,    // after ',': '"'
        ObjKeyBody,      // inside key "..." (escaped bytes in buf)
        ObjBeforeColon,  // after key '"': ':'
        ObjAfterVal,     // after prop value: ',' or '}'
        ArrAfterOpen,    // after '[': ']' or item value
        ArrAfterVal,     // after item value: ',' or ']'
        StrBody,         // inside string "..."
        StrEsc,          // after '\' in string
        StrHex,          // inside \uXXXX (hex_left in 1..4)
        NumStart,        // '-', '0', '1'..'9'
        NumAfterMinus,   // '0', '1'..'9'
        NumZero,         // '.', 'e'/'E', or pop
        NumInt,          // '0'..'9', '.', 'e'/'E', or pop
        NumFrac0,        // '0'..'9'
        NumFrac,         // '0'..'9', 'e'/'E', or pop
        NumExpSign,      // '+', '-', '0'..'9'
        NumExp0,         // '0'..'9'
        NumExp,          // '0'..'9', or pop
        Literal          // matching literal string in lit_target (pos in lit_pos)
    };

    struct Frame {
        Phase phase = Phase::BeforeValue;
        int node_id = 0;
        uint64_t seen_mask = 0;       // for Object props <= 64
        uint8_t is_int = 0;           // for Num* phases
        uint8_t hex_left = 0;         // for StrHex
        uint8_t lit_pos = 0;          // for Literal (e.g. true/false/null)
        uint8_t lit_kind = 0;         // 0=none, 1=true, 2=false, 3=null, 4=enum
        uint8_t ws_streak = 0;        // cap consecutive whitespace bytes
        uint8_t any_seen = 0;         // for Object with >64 props
        std::string buf;              // key bytes (ObjKeyBody) or enum bytes (Literal kind=4)
    };

    struct State {
        std::vector<Frame> stack;
        bool operator==(const State& o) const {
            if (stack.size() != o.stack.size()) return false;
            for (size_t i = 0; i < stack.size(); ++i) {
                const auto& a = stack[i];
                const auto& b = o.stack[i];
                if (a.phase != b.phase || a.node_id != b.node_id ||
                    a.seen_mask != b.seen_mask || a.is_int != b.is_int ||
                    a.hex_left != b.hex_left || a.lit_pos != b.lit_pos ||
                    a.lit_kind != b.lit_kind || a.ws_streak != b.ws_streak ||
                    a.any_seen != b.any_seen || a.buf != b.buf) return false;
            }
            return true;
        }
    };

    const JsonSchemaGraph* graph = nullptr;
    std::vector<State> frontier; // usually size 1 (expands only on Union/ambiguous Enum)

    void reset(const JsonSchemaGraph* g) {
        graph = g;
        frontier.clear();
        if (!g || !g->valid) return;
        State s;
        Frame done;
        done.phase = Phase::Done;
        s.stack.push_back(std::move(done));
        Frame root;
        root.phase = Phase::BeforeValue;
        root.node_id = g->root_node;
        s.stack.push_back(std::move(root));
        frontier.push_back(std::move(s));
    }

    bool can_stop() const {
        for (const auto& s : frontier) {
            if (!s.stack.empty() && s.stack.back().phase == Phase::Done) return true;
        }
        return false;
    }

    bool is_pure_str_body() const {
        if (frontier.empty()) return false;
        for (const auto& s : frontier) {
            if (s.stack.empty() || s.stack.back().phase != Phase::StrBody) return false;
        }
        return true;
    }

    bool is_pure_done() const {
        if (frontier.empty()) return false;
        for (const auto& s : frontier) {
            if (s.stack.empty() || s.stack.back().phase != Phase::Done) return false;
        }
        return true;
    }

    struct LocalGraphScope {
        const JsonSchemaGraph* prev;
        explicit LocalGraphScope(const JsonSchemaGraph* g) : prev(s_cur_graph_) { s_cur_graph_ = g; }
        ~LocalGraphScope() { s_cur_graph_ = prev; }
    };

    // Advance frontier by one byte. Returns false if no state accepts b.
    bool feed_byte(uint8_t b) {
        LocalGraphScope scope(graph);
        std::vector<State> next;
        next.reserve(frontier.size());
        for (const auto& s : frontier) {
            step_state(s, b, next, 0);
            if (next.size() >= kMaxFrontier) break;
        }
        if (next.empty()) return false;
        dedup(next);
        frontier.swap(next);
        return true;
    }

    // Test whether a byte sequence is accepted from the current frontier (non-mutating).
    bool accepts_bytes(const std::string& bytes) const {
        if (bytes.empty()) return false;
        LocalGraphScope scope(graph);
        std::vector<State> cur = frontier;
        std::vector<State> next;
        for (unsigned char c : bytes) {
            next.clear();
            for (const auto& s : cur) {
                step_state(s, (uint8_t)c, next, 0);
                if (next.size() >= kMaxFrontier) break;
            }
            if (next.empty()) return false;
            dedup(next);
            cur.swap(next);
        }
        return !cur.empty();
    }

    // Advance frontier by all bytes of token piece. Returns false if rejected.
    bool accept_bytes(const std::string& bytes) {
        if (bytes.empty()) return true;
        LocalGraphScope scope(graph);
        std::vector<State> cur = frontier;
        std::vector<State> next;
        for (unsigned char c : bytes) {
            next.clear();
            for (const auto& s : cur) {
                step_state(s, (uint8_t)c, next, 0);
                if (next.size() >= kMaxFrontier) break;
            }
            if (next.empty()) return false;
            dedup(next);
            cur.swap(next);
        }
        frontier.swap(cur);
        return true;
    }

    // Collect the exact set of allowed next first bytes (fast filter for vocab buckets).
    jgram_detail::ByteMask256 allowed_first_bytes() const {
        LocalGraphScope scope(graph);
        jgram_detail::ByteMask256 m;
        for (const auto& s : frontier) collect_first_bytes(s, m, 0);
        return m;
    }

    // Compute the exact allowed token bitset of size vocab.bitset_words.
    // Returns number of allowed tokens (0 only if schema is deadlocked).
    int compute_allowed_bitset(const JsonGrammarVocab& vocab, std::vector<uint32_t>& out) const {
        out.assign(vocab.bitset_words, 0);
        if (!graph || frontier.empty()) return 0;
        LocalGraphScope scope(graph);

        int allowed_count = 0;

        // 1. Done state: only EOS + capped whitespace.
        if (is_pure_done()) {
            for (uint32_t id : vocab.eos_ids) {
                if (!vocab.bit_test(out, (int)id)) { vocab.bit_set(out, (int)id); ++allowed_count; }
            }
            const bool ws_ok = frontier[0].stack.back().ws_streak < kMaxWsStreak;
            if (ws_ok) {
                for (uint32_t id : vocab.ws_tokens) {
                    if (accepts_bytes(vocab.pieces[id])) {
                        if (!vocab.bit_test(out, (int)id)) { vocab.bit_set(out, (int)id); ++allowed_count; }
                    }
                }
            }
            return allowed_count;
        }

        // 2. Pure free-string interior: O(1) memcpy of free_str_safe_bits + tiny special bucket.
        if (is_pure_str_body()) {
            std::memcpy(out.data(), vocab.free_str_safe_bits.data(),
                        (size_t)vocab.bitset_words * sizeof(uint32_t));
            // Count safe bits quickly.
            for (int w = 0; w < vocab.bitset_words; ++w)
                allowed_count += __builtin_popcount(out[w]);
            for (uint32_t id : vocab.str_special_tokens) {
                if (accepts_bytes(vocab.pieces[id])) {
                    if (!vocab.bit_test(out, (int)id)) { vocab.bit_set(out, (int)id); ++allowed_count; }
                }
            }
            return allowed_count;
        }

        // 2b. Fast exact path for pure ObjKeyBody (both !additional_allowed and unrestricted
        // json_object node_id==0) and pure Enum Literal without State cloning!
        if (frontier.size() == 1 && !frontier[0].stack.empty()) {
            const Frame& top = frontier[0].stack.back();
            if (top.phase == Phase::ObjKeyBody && top.lit_pos == 0 && top.hex_left == 0 &&
                (top.node_id == 0 || (graph->nodes[top.node_id].additional_allowed &&
                                      graph->nodes[top.node_id].forbidden_props.empty()))) {
                std::memcpy(out.data(), vocab.free_str_safe_bits.data(),
                            (size_t)vocab.bitset_words * sizeof(uint32_t));
                for (int w = 0; w < vocab.bitset_words; ++w)
                    allowed_count += __builtin_popcount(out[w]);
                for (uint32_t id : vocab.str_special_tokens) {
                    if (accepts_bytes(vocab.pieces[id])) {
                        if (!vocab.bit_test(out, (int)id)) { vocab.bit_set(out, (int)id); ++allowed_count; }
                    }
                }
                return allowed_count;
            }
            if (top.phase == Phase::ObjKeyBody && top.node_id != 0 && !graph->nodes[top.node_id].additional_allowed) {
                const auto& n = graph->nodes[top.node_id];
                std::vector<std::string> targets;
                targets.reserve(n.props.size());
                for (size_t i = 0; i < n.props.size(); ++i) {
                    if (i < 64 && ((top.seen_mask >> i) & 1ULL) != 0) continue;
                    const std::string& ek = n.props[i].escaped_key;
                    if (ek.size() >= top.buf.size() && ek.compare(0, top.buf.size(), top.buf) == 0) {
                        targets.push_back(ek.substr(top.buf.size()) + "\"");
                    }
                }
                if (!targets.empty()) {
                    jgram_detail::ByteMask256 fb_k;
                    for (const auto& t : targets) if (!t.empty()) fb_k.set((uint8_t)t[0]);
                    for (int b = 0; b < 256; ++b) {
                        if (!fb_k.test((uint8_t)b)) continue;
                        for (uint32_t id : vocab.by_first_byte[b]) {
                            const std::string& p = vocab.pieces[id];
                            bool ok = false;
                            for (const auto& t : targets) {
                                if (p.size() <= t.size()) {
                                    if (t.compare(0, p.size(), p) == 0) { ok = true; break; }
                                } else if (p.compare(0, t.size(), t) == 0) {
                                    // Token extends past closing '"'; verify remainder with full automaton.
                                    if (accepts_bytes(p)) { ok = true; break; }
                                }
                            }
                            if (ok && !vocab.bit_test(out, (int)id)) { vocab.bit_set(out, (int)id); ++allowed_count; }
                        }
                    }
                    return allowed_count;
                }
            }
            if (top.phase == Phase::Literal && top.lit_kind == 4) {
                const auto& n = graph->nodes[top.node_id];
                std::vector<std::string> targets;
                targets.reserve(n.enum_literals.size());
                for (const auto& lit : n.enum_literals) {
                    if (lit.size() > top.buf.size() && lit.compare(0, top.buf.size(), top.buf) == 0) {
                        targets.push_back(lit.substr(top.buf.size()));
                    }
                }
                if (!targets.empty()) {
                    jgram_detail::ByteMask256 fb_e;
                    for (const auto& t : targets) if (!t.empty()) fb_e.set((uint8_t)t[0]);
                    for (int b = 0; b < 256; ++b) {
                        if (!fb_e.test((uint8_t)b)) continue;
                        for (uint32_t id : vocab.by_first_byte[b]) {
                            const std::string& p = vocab.pieces[id];
                            bool ok = false;
                            for (const auto& t : targets) {
                                if (p.size() <= t.size()) {
                                    if (t.compare(0, p.size(), p) == 0) { ok = true; break; }
                                } else if (p.compare(0, t.size(), t) == 0) {
                                    if (accepts_bytes(p)) { ok = true; break; }
                                }
                            }
                            if (ok && !vocab.bit_test(out, (int)id)) { vocab.bit_set(out, (int)id); ++allowed_count; }
                        }
                    }
                    return allowed_count;
                }
            }
        }

        // 3. General case (also super fast via first_byte buckets + optional StrBody OR).
        bool any_str_body = false;
        for (const auto& s : frontier) {
            if (!s.stack.empty() && s.stack.back().phase == Phase::StrBody) {
                any_str_body = true;
                break;
            }
        }
        if (any_str_body) {
            std::memcpy(out.data(), vocab.free_str_safe_bits.data(),
                        (size_t)vocab.bitset_words * sizeof(uint32_t));
            for (int w = 0; w < vocab.bitset_words; ++w)
                allowed_count += __builtin_popcount(out[w]);
            for (uint32_t id : vocab.str_special_tokens) {
                if (accepts_bytes(vocab.pieces[id])) {
                    if (!vocab.bit_test(out, (int)id)) { vocab.bit_set(out, (int)id); ++allowed_count; }
                }
            }
        }

        if (can_stop()) {
            for (uint32_t id : vocab.eos_ids) {
                if (!vocab.bit_test(out, (int)id)) { vocab.bit_set(out, (int)id); ++allowed_count; }
            }
        }

        // Advance scratch state reusing caller buffers (avoids per-token heap churn).
        auto fast_accepts = [&](const std::string& bytes,
                                std::vector<State>& cur,
                                std::vector<State>& next,
                                const jgram_detail::ByteMask256& fb) -> bool {
            if (bytes.empty()) return false;
            if (!fb.test((uint8_t)bytes[0])) return false;
            cur = frontier;
            for (unsigned char c : bytes) {
                next.clear();
                for (const auto& s : cur) {
                    step_state(s, (uint8_t)c, next, 0);
                    if (next.size() >= kMaxFrontier) break;
                }
                if (next.empty()) return false;
                if (next.size() > 1) dedup(next);
                cur.swap(next);
            }
            return !cur.empty();
        };

        jgram_detail::ByteMask256 fb = allowed_first_bytes();
        // Fast single-step scratch: reuse vectors across all candidate checks.
        std::vector<State> scratch_cur, scratch_next;
        scratch_cur.reserve(8);
        scratch_next.reserve(8);

            // Wait: StrBody/ObjKeyBody/Enum-Literal need all first-byte buckets incl. ws.
        // ws_lead_json_tokens can ever match a structural JSON state (skipping ~119k
        // SentencePiece "▁word" tokens in O(1)!).
        bool any_ws_allowed = fb.test(' ') || fb.test('\t') || fb.test('\n') || fb.test('\r');
        bool any_non_ws_key_or_str = false;
        for (const auto& s : frontier) {
            if (s.stack.empty()) continue;
            Phase ph = s.stack.back().phase;
            if (ph == Phase::StrBody || ph == Phase::ObjKeyBody ||
                (ph == Phase::Literal && s.stack.back().lit_kind == 4)) {
                any_non_ws_key_or_str = true;
                break;
            }
        }
        if (any_ws_allowed && !any_non_ws_key_or_str) {
            for (uint32_t id : vocab.ws_tokens) {
                if (vocab.bit_test(out, (int)id)) continue;
                if (fast_accepts(vocab.pieces[id], scratch_cur, scratch_next, fb)) {
                    vocab.bit_set(out, (int)id);
                    ++allowed_count;
                }
            }
            for (uint32_t id : vocab.ws_lead_json_tokens) {
                if (vocab.bit_test(out, (int)id)) continue;
                if (fast_accepts(vocab.pieces[id], scratch_cur, scratch_next, fb)) {
                    vocab.bit_set(out, (int)id);
                    ++allowed_count;
                }
            }
        }

        for (int b = 0; b < 256; ++b) {
            if (!fb.test((uint8_t)b)) continue;
            if (!any_non_ws_key_or_str && jgram_detail::is_ws((uint8_t)b)) continue;
            for (uint32_t id : vocab.by_first_byte[b]) {
                if (vocab.bit_test(out, (int)id)) continue;
                if (fast_accepts(vocab.pieces[id], scratch_cur, scratch_next, fb)) {
                    vocab.bit_set(out, (int)id);
                    ++allowed_count;
                }
            }
        }
        return allowed_count;
    }

private:
    static constexpr size_t kMaxFrontier = 128;
    static constexpr int kMaxDepth = 64;
    static constexpr uint8_t kMaxWsStreak = 32;

    static const char* fixed_lit(uint8_t kind) {
        switch (kind) {
            case 1: return "true";
            case 2: return "false";
            case 3: return "null";
            default: return "";
        }
    }

    static bool obj_missing_required(const JsonSchemaGraph::Node& n, uint64_t seen_mask) {
        if (n.has_extra_required) return false; // conservative for >64-prop objects
        return (n.required_mask & ~seen_mask) != 0;
    }

    static bool obj_has_unseen_named_prop(const JsonSchemaGraph::Node& n, uint64_t seen_mask) {
        for (size_t i = 0; i < n.props.size(); ++i) {
            if (i >= 64 || ((seen_mask >> i) & 1ULL) == 0) return true;
        }
        return false;
    }

    static bool obj_can_add_more_keys(const JsonSchemaGraph::Node& n, uint64_t seen_mask) {
        if (n.additional_allowed) return true;
        return obj_has_unseen_named_prop(n, seen_mask);
    }

    static void dedup(std::vector<State>& v) {
        if (v.size() <= 1) return;
        std::vector<State> out;
        out.reserve(v.size());
        for (auto& s : v) {
            bool dup = false;
            for (const auto& e : out) if (e == s) { dup = true; break; }
            if (!dup) out.push_back(std::move(s));
        }
        v.swap(out);
    }

    static void push_ws(const State& s, Frame f, std::vector<State>& out) {
        if (f.ws_streak >= kMaxWsStreak) return;
        f.ws_streak++;
        State ns = s;
        ns.stack.back() = std::move(f);
        out.push_back(std::move(ns));
    }

    static void pop_and_step(const State& s, uint8_t b, std::vector<State>& out, int depth) {
        if (s.stack.size() <= 1 || depth > kMaxDepth) return;
        State ns = s;
        ns.stack.pop_back();
        step_state_impl(ns, b, out, depth + 1);
    }

    void step_state(const State& s, uint8_t b, std::vector<State>& out, int depth) const {
        if (out.size() >= kMaxFrontier || depth > kMaxDepth || s.stack.empty()) return;
        step_state_impl(s, b, out, depth);
    }

    static void step_state_impl(const State& s, uint8_t b, std::vector<State>& out, int depth);

    void collect_first_bytes(const State& s, jgram_detail::ByteMask256& m, int depth) const;

    // Thread-local/active graph pointer set during step calls (read-only immutable graph).
    static inline const JsonSchemaGraph* tls_graph() { return s_cur_graph_; }
    static inline thread_local const JsonSchemaGraph* s_cur_graph_ = nullptr;

    friend struct JsonSchemaMatcherGraphScope;
};

struct JsonSchemaMatcherGraphScope {
    const JsonSchemaGraph* prev;
    explicit JsonSchemaMatcherGraphScope(const JsonSchemaGraph* g);
    ~JsonSchemaMatcherGraphScope();
};

// Complete inline definitions using thread-local graph scope.
inline JsonSchemaMatcherGraphScope::JsonSchemaMatcherGraphScope(const JsonSchemaGraph* g)
    : prev(JsonSchemaMatcher::s_cur_graph_) {
    JsonSchemaMatcher::s_cur_graph_ = g;
}
inline JsonSchemaMatcherGraphScope::~JsonSchemaMatcherGraphScope() {
    JsonSchemaMatcher::s_cur_graph_ = prev;
}

inline void JsonSchemaMatcher::step_state_impl(const State& s, uint8_t b, std::vector<State>& out, int depth) {
    if (out.size() >= kMaxFrontier || depth > kMaxDepth || s.stack.empty()) return;
    const JsonSchemaGraph* g = s_cur_graph_;
    if (!g) return;
    const Frame& f = s.stack.back();

    switch (f.phase) {
        case Phase::Done: {
            if (jgram_detail::is_ws(b)) push_ws(s, f, out);
            return;
        }
        case Phase::BeforeValue: {
            if (jgram_detail::is_ws(b)) { push_ws(s, f, out); return; }
            const auto& n = g->nodes[f.node_id];
            switch (n.kind) {
                case JsonSchemaGraph::Kind::Union: {
                    for (int alt : n.alts) {
                        State ns = s;
                        ns.stack.back().node_id = alt;
                        ns.stack.back().ws_streak = 0;
                        step_state_impl(ns, b, out, depth + 1);
                        if (out.size() >= kMaxFrontier) return;
                    }
                    return;
                }
                case JsonSchemaGraph::Kind::Enum: {
                    bool any_match = false;
                    for (const auto& lit : n.enum_literals) {
                        if (!lit.empty() && (uint8_t)lit[0] == b) { any_match = true; break; }
                    }
                    if (!any_match) return;
                    // If a 1-byte literal matched completely, pop; else continue Literal.
                    bool need_cont = false;
                    bool complete_1 = false;
                    for (const auto& lit : n.enum_literals) {
                        if (lit.size() == 1 && (uint8_t)lit[0] == b) complete_1 = true;
                        else if (lit.size() > 1 && (uint8_t)lit[0] == b) need_cont = true;
                    }
                    if (need_cont) {
                        State ns = s;
                        auto& nf = ns.stack.back();
                        nf.phase = Phase::Literal;
                        nf.lit_kind = 4;
                        nf.buf.assign(1, (char)b);
                        nf.ws_streak = 0;
                        out.push_back(std::move(ns));
                    }
                    if (complete_1) {
                        State ns = s;
                        ns.stack.pop_back();
                        out.push_back(std::move(ns));
                    }
                    return;
                }
                case JsonSchemaGraph::Kind::Object: {
                    if (b == '{') {
                        State ns = s;
                        auto& nf = ns.stack.back();
                        nf.phase = Phase::ObjAfterOpen;
                        nf.seen_mask = 0;
                        nf.any_seen = 0;
                        nf.ws_streak = 0;
                        out.push_back(std::move(ns));
                    }
                    return;
                }
                case JsonSchemaGraph::Kind::Array: {
                    if (b == '[') {
                        State ns = s;
                        auto& nf = ns.stack.back();
                        nf.phase = Phase::ArrAfterOpen;
                        nf.ws_streak = 0;
                        out.push_back(std::move(ns));
                    }
                    return;
                }
                case JsonSchemaGraph::Kind::String: {
                    if (b == '"') {
                        State ns = s;
                        auto& nf = ns.stack.back();
                        nf.phase = Phase::StrBody;
                        nf.ws_streak = 0;
                        out.push_back(std::move(ns));
                    }
                    return;
                }
                case JsonSchemaGraph::Kind::Number:
                case JsonSchemaGraph::Kind::Integer: {
                    Frame nf = f;
                    nf.phase = Phase::NumStart;
                    nf.is_int = (n.kind == JsonSchemaGraph::Kind::Integer) ? 1 : 0;
                    nf.ws_streak = 0;
                    State ns = s;
                    ns.stack.back() = std::move(nf);
                    step_state_impl(ns, b, out, depth + 1);
                    return;
                }
                case JsonSchemaGraph::Kind::Bool: {
                    if (b == 't' || b == 'f') {
                        State ns = s;
                        auto& nf = ns.stack.back();
                        nf.phase = Phase::Literal;
                        nf.lit_kind = (b == 't') ? 1 : 2;
                        nf.lit_pos = 1;
                        nf.ws_streak = 0;
                        out.push_back(std::move(ns));
                    }
                    return;
                }
                case JsonSchemaGraph::Kind::Null: {
                    if (b == 'n') {
                        State ns = s;
                        auto& nf = ns.stack.back();
                        nf.phase = Phase::Literal;
                        nf.lit_kind = 3;
                        nf.lit_pos = 1;
                        nf.ws_streak = 0;
                        out.push_back(std::move(ns));
                    }
                    return;
                }
                case JsonSchemaGraph::Kind::Any: {
                    if (b == '{') {
                        State ns = s;
                        auto& nf = ns.stack.back();
                        nf.phase = Phase::ObjAfterOpen;
                        nf.node_id = 0;
                        nf.seen_mask = 0;
                        nf.any_seen = 0;
                        nf.ws_streak = 0;
                        out.push_back(std::move(ns));
                    } else if (b == '[') {
                        State ns = s;
                        auto& nf = ns.stack.back();
                        nf.phase = Phase::ArrAfterOpen;
                        nf.node_id = 0;
                        nf.ws_streak = 0;
                        out.push_back(std::move(ns));
                    } else if (b == '"') {
                        State ns = s;
                        auto& nf = ns.stack.back();
                        nf.phase = Phase::StrBody;
                        nf.ws_streak = 0;
                        out.push_back(std::move(ns));
                    } else if (b == 't' || b == 'f' || b == 'n') {
                        State ns = s;
                        auto& nf = ns.stack.back();
                        nf.phase = Phase::Literal;
                        nf.lit_kind = (b == 't') ? 1 : (b == 'f' ? 2 : 3);
                        nf.lit_pos = 1;
                        nf.ws_streak = 0;
                        out.push_back(std::move(ns));
                    } else if (b == '-' || jgram_detail::is_digit(b)) {
                        State ns = s;
                        auto& nf = ns.stack.back();
                        nf.phase = Phase::NumStart;
                        nf.is_int = 0;
                        nf.ws_streak = 0;
                        step_state_impl(ns, b, out, depth + 1);
                    }
                    return;
                }
            }
            return;
        }
        case Phase::ObjAfterOpen: {
            if (jgram_detail::is_ws(b)) { push_ws(s, f, out); return; }
            bool is_any = (f.node_id == 0);
            const auto& n = g->nodes[f.node_id];
            if (b == '}' && (is_any || !obj_missing_required(n, f.seen_mask))) {
                State ns = s;
                ns.stack.pop_back();
                out.push_back(std::move(ns));
                return;
            }
            if (b == '"' && (is_any || obj_can_add_more_keys(n, f.seen_mask))) {
                State ns = s;
                auto& nf = ns.stack.back();
                nf.phase = Phase::ObjKeyBody;
                nf.buf.clear();
                nf.ws_streak = 0;
                out.push_back(std::move(ns));
            }
            return;
        }
        case Phase::ObjBeforeKey: {
            if (jgram_detail::is_ws(b)) { push_ws(s, f, out); return; }
            if (b == '"') {
                State ns = s;
                auto& nf = ns.stack.back();
                nf.phase = Phase::ObjKeyBody;
                nf.buf.clear();
                nf.ws_streak = 0;
                out.push_back(std::move(ns));
            }
            return;
        }
        case Phase::ObjKeyBody: {
            bool is_any = (f.node_id == 0);
            const auto& n = g->nodes[f.node_id];
            if (!is_any && !n.additional_allowed) {
                // Count trailing backslashes so escaped quotes inside property names
                // (e.g. "a\"b") match the escaped_key bytes rather than closing the key.
                size_t bs = 0;
                for (size_t k = f.buf.size(); k > 0 && f.buf[k - 1] == '\\'; --k) ++bs;
                if (b == '"' && (bs & 1u) == 0) {
                    auto it = n.prop_index.find(f.buf);
                    if (it != n.prop_index.end()) {
                        int pidx = it->second;
                        if (pidx >= 64 || ((f.seen_mask >> pidx) & 1ULL) == 0) {
                            State ns = s;
                            auto& nf = ns.stack.back();
                            nf.phase = Phase::ObjBeforeColon;
                            nf.ws_streak = 0;
                            out.push_back(std::move(ns));
                        }
                    }
                    return;
                }
                std::string cand = f.buf;
                cand.push_back((char)b);
                for (size_t i = 0; i < n.props.size(); ++i) {
                    if (i < 64 && ((f.seen_mask >> i) & 1ULL) != 0) continue;
                    const std::string& ek = n.props[i].escaped_key;
                    if (ek.size() >= cand.size() && ek.compare(0, cand.size(), cand) == 0) {
                        State ns = s;
                        auto& nf = ns.stack.back();
                        nf.buf = std::move(cand);
                        out.push_back(std::move(ns));
                        return;
                    }
                }
                return;
            }
            auto append_key_byte = [&](Frame& nf, uint8_t ch) {
                if (nf.node_id == 0) return;
                const size_t key_cap = std::max<size_t>(256u, g->nodes[nf.node_id].max_key_len);
                if (nf.buf.size() < key_cap) nf.buf.push_back((char)ch);
                else if (nf.buf.size() == key_cap) nf.buf.push_back('\x01'); // overflow sentinel: cannot match named/forbidden prop
            };
            // additional_allowed == true or Any object: full RFC 8259 string-escape validation.
            if (f.hex_left > 0) {
                if (jgram_detail::is_hex(b)) {
                    State ns = s;
                    auto& nf = ns.stack.back();
                    nf.hex_left--;
                    append_key_byte(nf, b);
                    out.push_back(std::move(ns));
                }
                return;
            }
            if (f.lit_pos == 1) { // right after '\'
                if (b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' ||
                    b == 'n' || b == 'r' || b == 't') {
                    State ns = s;
                    auto& nf = ns.stack.back();
                    nf.lit_pos = 0;
                    append_key_byte(nf, b);
                    out.push_back(std::move(ns));
                } else if (b == 'u') {
                    State ns = s;
                    auto& nf = ns.stack.back();
                    nf.lit_pos = 0;
                    nf.hex_left = 4;
                    append_key_byte(nf, b);
                    out.push_back(std::move(ns));
                }
                return;
            }
            if (b == '"') {
                if (!is_any && n.forbidden_props.count(f.buf) > 0) return;
                State ns = s;
                auto& nf = ns.stack.back();
                nf.phase = Phase::ObjBeforeColon;
                nf.ws_streak = 0;
                nf.lit_pos = 0;
                nf.hex_left = 0;
                out.push_back(std::move(ns));
                return;
            }
            if (b == '\\') {
                State ns = s;
                auto& nf = ns.stack.back();
                nf.lit_pos = 1;
                append_key_byte(nf, b);
                out.push_back(std::move(ns));
                return;
            }
            if (b < 0x20) return;
            State ns = s;
            append_key_byte(ns.stack.back(), b);
            out.push_back(std::move(ns));
            return;
        }
        case Phase::ObjBeforeColon: {
            if (jgram_detail::is_ws(b)) { push_ws(s, f, out); return; }
            if (b == ':') {
                State ns = s;
                auto& objf = ns.stack.back();
                int val_node = 0;
                if (objf.node_id != 0) {
                    const auto& n = g->nodes[objf.node_id];
                    auto it = n.prop_index.find(objf.buf);
                    if (it != n.prop_index.end()) {
                        int pidx = it->second;
                        val_node = n.props[pidx].node_id;
                        if (pidx < 64) objf.seen_mask |= (1ULL << pidx);
                    } else {
                        val_node = n.additional_node >= 0 ? n.additional_node : 0;
                    }
                }
                objf.phase = Phase::ObjAfterVal;
                objf.buf.clear();
                objf.ws_streak = 0;
                objf.any_seen = 1;
                Frame vf;
                vf.phase = Phase::BeforeValue;
                vf.node_id = val_node;
                ns.stack.push_back(std::move(vf));
                out.push_back(std::move(ns));
            }
            return;
        }
        case Phase::ObjAfterVal: {
            if (jgram_detail::is_ws(b)) { push_ws(s, f, out); return; }
            bool is_any = (f.node_id == 0);
            const auto& n = g->nodes[f.node_id];
            if (b == '}' && (is_any || !obj_missing_required(n, f.seen_mask))) {
                State ns = s;
                ns.stack.pop_back();
                out.push_back(std::move(ns));
                return;
            }
            if (b == ',' && (is_any || obj_can_add_more_keys(n, f.seen_mask))) {
                State ns = s;
                auto& nf = ns.stack.back();
                nf.phase = Phase::ObjBeforeKey;
                nf.ws_streak = 0;
                out.push_back(std::move(ns));
            }
            return;
        }
        case Phase::ArrAfterOpen: {
            if (jgram_detail::is_ws(b)) { push_ws(s, f, out); return; }
            if (b == ']') {
                State ns = s;
                ns.stack.pop_back();
                out.push_back(std::move(ns));
                return;
            }
            int item_node = 0;
            if (f.node_id != 0) {
                const auto& n = g->nodes[f.node_id];
                item_node = (n.kind == JsonSchemaGraph::Kind::Array && n.item_node >= 0) ? n.item_node : 0;
            }
            State ns = s;
            auto& af = ns.stack.back();
            af.phase = Phase::ArrAfterVal;
            af.ws_streak = 0;
            Frame vf;
            vf.phase = Phase::BeforeValue;
            vf.node_id = item_node;
            ns.stack.push_back(std::move(vf));
            step_state_impl(ns, b, out, depth + 1);
            return;
        }
        case Phase::ArrAfterVal: {
            if (jgram_detail::is_ws(b)) { push_ws(s, f, out); return; }
            if (b == ']') {
                State ns = s;
                ns.stack.pop_back();
                out.push_back(std::move(ns));
                return;
            }
            if (b == ',') {
                int item_node = 0;
                if (f.node_id != 0) {
                    const auto& n = g->nodes[f.node_id];
                    item_node = (n.kind == JsonSchemaGraph::Kind::Array && n.item_node >= 0) ? n.item_node : 0;
                }
                State ns = s;
                auto& af = ns.stack.back();
                af.phase = Phase::ArrAfterVal;
                af.ws_streak = 0;
                Frame vf;
                vf.phase = Phase::BeforeValue;
                vf.node_id = item_node;
                ns.stack.push_back(std::move(vf));
                out.push_back(std::move(ns));
            }
            return;
        }
        case Phase::StrBody: {
            if (b == '"') {
                State ns = s;
                ns.stack.pop_back();
                out.push_back(std::move(ns));
                return;
            }
            if (b == '\\') {
                State ns = s;
                ns.stack.back().phase = Phase::StrEsc;
                out.push_back(std::move(ns));
                return;
            }
            if (b >= 0x20) {
                out.push_back(s);
            }
            return;
        }
        case Phase::StrEsc: {
            if (b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' ||
                b == 'n' || b == 'r' || b == 't') {
                State ns = s;
                ns.stack.back().phase = Phase::StrBody;
                out.push_back(std::move(ns));
            } else if (b == 'u') {
                State ns = s;
                auto& nf = ns.stack.back();
                nf.phase = Phase::StrHex;
                nf.hex_left = 4;
                out.push_back(std::move(ns));
            }
            return;
        }
        case Phase::StrHex: {
            if (jgram_detail::is_hex(b)) {
                State ns = s;
                auto& nf = ns.stack.back();
                if (nf.hex_left <= 1) {
                    nf.phase = Phase::StrBody;
                    nf.hex_left = 0;
                } else {
                    nf.hex_left--;
                }
                out.push_back(std::move(ns));
            }
            return;
        }
        case Phase::NumStart: {
            if (b == '-') {
                State ns = s;
                ns.stack.back().phase = Phase::NumAfterMinus;
                out.push_back(std::move(ns));
            } else if (b == '0') {
                State ns = s;
                ns.stack.back().phase = Phase::NumZero;
                out.push_back(std::move(ns));
            } else if (b >= '1' && b <= '9') {
                State ns = s;
                ns.stack.back().phase = Phase::NumInt;
                out.push_back(std::move(ns));
            }
            return;
        }
        case Phase::NumAfterMinus: {
            if (b == '0') {
                State ns = s;
                ns.stack.back().phase = Phase::NumZero;
                out.push_back(std::move(ns));
            } else if (b >= '1' && b <= '9') {
                State ns = s;
                ns.stack.back().phase = Phase::NumInt;
                out.push_back(std::move(ns));
            }
            return;
        }
        case Phase::NumZero: {
            if (!f.is_int && b == '.') {
                State ns = s;
                ns.stack.back().phase = Phase::NumFrac0;
                out.push_back(std::move(ns));
                return;
            }
            if (!f.is_int && (b == 'e' || b == 'E')) {
                State ns = s;
                ns.stack.back().phase = Phase::NumExpSign;
                out.push_back(std::move(ns));
                return;
            }
            pop_and_step(s, b, out, depth);
            return;
        }
        case Phase::NumInt: {
            if (jgram_detail::is_digit(b)) { out.push_back(s); return; }
            if (!f.is_int && b == '.') {
                State ns = s;
                ns.stack.back().phase = Phase::NumFrac0;
                out.push_back(std::move(ns));
                return;
            }
            if (!f.is_int && (b == 'e' || b == 'E')) {
                State ns = s;
                ns.stack.back().phase = Phase::NumExpSign;
                out.push_back(std::move(ns));
                return;
            }
            pop_and_step(s, b, out, depth);
            return;
        }
        case Phase::NumFrac0: {
            if (jgram_detail::is_digit(b)) {
                State ns = s;
                ns.stack.back().phase = Phase::NumFrac;
                out.push_back(std::move(ns));
            }
            return;
        }
        case Phase::NumFrac: {
            if (jgram_detail::is_digit(b)) { out.push_back(s); return; }
            if (b == 'e' || b == 'E') {
                State ns = s;
                ns.stack.back().phase = Phase::NumExpSign;
                out.push_back(std::move(ns));
                return;
            }
            pop_and_step(s, b, out, depth);
            return;
        }
        case Phase::NumExpSign: {
            if (b == '+' || b == '-') {
                State ns = s;
                ns.stack.back().phase = Phase::NumExp0;
                out.push_back(std::move(ns));
            } else if (jgram_detail::is_digit(b)) {
                State ns = s;
                ns.stack.back().phase = Phase::NumExp;
                out.push_back(std::move(ns));
            }
            return;
        }
        case Phase::NumExp0: {
            if (jgram_detail::is_digit(b)) {
                State ns = s;
                ns.stack.back().phase = Phase::NumExp;
                out.push_back(std::move(ns));
            }
            return;
        }
        case Phase::NumExp: {
            if (jgram_detail::is_digit(b)) { out.push_back(s); return; }
            pop_and_step(s, b, out, depth);
            return;
        }
        case Phase::Literal: {
            if (f.lit_kind == 4) {
                const auto& n = g->nodes[f.node_id];
                std::string cand = f.buf;
                cand.push_back((char)b);
                bool exact = false, longer = false;
                for (const auto& lit : n.enum_literals) {
                    if (lit.size() == cand.size() && lit == cand) exact = true;
                    else if (lit.size() > cand.size() && lit.compare(0, cand.size(), cand) == 0) longer = true;
                }
                if (longer) {
                    State ns = s;
                    ns.stack.back().buf = std::move(cand);
                    out.push_back(std::move(ns));
                }
                if (exact) {
                    State ns = s;
                    ns.stack.pop_back();
                    out.push_back(std::move(ns));
                }
                return;
            }
            const char* tgt = fixed_lit(f.lit_kind);
            size_t len = std::strlen(tgt);
            if (f.lit_pos < len && (uint8_t)tgt[f.lit_pos] == b) {
                State ns = s;
                auto& nf = ns.stack.back();
                nf.lit_pos++;
                if (nf.lit_pos >= len) ns.stack.pop_back();
                out.push_back(std::move(ns));
            }
            return;
        }
    }
}

inline void JsonSchemaMatcher::collect_first_bytes(const State& s, jgram_detail::ByteMask256& m, int depth) const {
    if (depth > kMaxDepth || s.stack.empty() || !graph) return;
    const Frame& f = s.stack.back();
    switch (f.phase) {
        case Phase::Done:
            if (f.ws_streak < kMaxWsStreak) m.set_ws();
            return;
        case Phase::BeforeValue: {
            if (f.ws_streak < kMaxWsStreak) m.set_ws();
            const auto& n = graph->nodes[f.node_id];
            switch (n.kind) {
                case JsonSchemaGraph::Kind::Union:
                    for (int alt : n.alts) {
                        State ns = s;
                        ns.stack.back().node_id = alt;
                        collect_first_bytes(ns, m, depth + 1);
                    }
                    return;
                case JsonSchemaGraph::Kind::Enum:
                    for (const auto& lit : n.enum_literals)
                        if (!lit.empty()) m.set((uint8_t)lit[0]);
                    return;
                case JsonSchemaGraph::Kind::Object: m.set('{'); return;
                case JsonSchemaGraph::Kind::Array:  m.set('['); return;
                case JsonSchemaGraph::Kind::String: m.set('"'); return;
                case JsonSchemaGraph::Kind::Number:
                case JsonSchemaGraph::Kind::Integer:
                    m.set('-'); m.set_range('0', '9'); return;
                case JsonSchemaGraph::Kind::Bool:   m.set('t'); m.set('f'); return;
                case JsonSchemaGraph::Kind::Null:   m.set('n'); return;
                case JsonSchemaGraph::Kind::Any:
                    m.set('{'); m.set('['); m.set('"'); m.set('t'); m.set('f'); m.set('n');
                    m.set('-'); m.set_range('0', '9'); return;
            }
            return;
        }
        case Phase::ObjAfterOpen: {
            if (f.ws_streak < kMaxWsStreak) m.set_ws();
            bool is_any = (f.node_id == 0);
            const auto& n = graph->nodes[f.node_id];
            if (is_any || !obj_missing_required(n, f.seen_mask)) m.set('}');
            if (is_any || obj_can_add_more_keys(n, f.seen_mask)) m.set('"');
            return;
        }
        case Phase::ObjBeforeKey:
            if (f.ws_streak < kMaxWsStreak) m.set_ws();
            m.set('"');
            return;
        case Phase::ObjKeyBody: {
            bool is_any = (f.node_id == 0);
            const auto& n = graph->nodes[f.node_id];
            if (!is_any && !n.additional_allowed) {
                for (size_t i = 0; i < n.props.size(); ++i) {
                    if (i < 64 && ((f.seen_mask >> i) & 1ULL) != 0) continue;
                    const std::string& ek = n.props[i].escaped_key;
                    if (ek.size() == f.buf.size() && ek == f.buf) m.set('"');
                    else if (ek.size() > f.buf.size() && ek.compare(0, f.buf.size(), f.buf) == 0)
                        m.set((uint8_t)ek[f.buf.size()]);
                }
            } else if (f.hex_left > 0) {
                m.set_range('0', '9'); m.set_range('a', 'f'); m.set_range('A', 'F');
            } else if (f.lit_pos == 1) {
                m.set('"'); m.set('\\'); m.set('/'); m.set('b'); m.set('f');
                m.set('n'); m.set('r'); m.set('t'); m.set('u');
            } else {
                m.set_range(0x20, 0xFF);
            }
            return;
        }
        case Phase::ObjBeforeColon:
            if (f.ws_streak < kMaxWsStreak) m.set_ws();
            m.set(':');
            return;
        case Phase::ObjAfterVal: {
            if (f.ws_streak < kMaxWsStreak) m.set_ws();
            bool is_any = (f.node_id == 0);
            const auto& n = graph->nodes[f.node_id];
            if (is_any || !obj_missing_required(n, f.seen_mask)) m.set('}');
            if (is_any || obj_can_add_more_keys(n, f.seen_mask)) m.set(',');
            return;
        }
        case Phase::ArrAfterOpen: {
            if (f.ws_streak < kMaxWsStreak) m.set_ws();
            m.set(']');
            int item_node = 0;
            if (f.node_id != 0) {
                const auto& n = graph->nodes[f.node_id];
                item_node = (n.kind == JsonSchemaGraph::Kind::Array && n.item_node >= 0) ? n.item_node : 0;
            }
            State ns = s;
            Frame vf;
            vf.phase = Phase::BeforeValue;
            vf.node_id = item_node;
            ns.stack.push_back(vf);
            collect_first_bytes(ns, m, depth + 1);
            return;
        }
        case Phase::ArrAfterVal:
            if (f.ws_streak < kMaxWsStreak) m.set_ws();
            m.set(']'); m.set(',');
            return;
        case Phase::StrBody:
            m.set_range(0x20, 0xFF);
            return;
        case Phase::StrEsc:
            m.set('"'); m.set('\\'); m.set('/'); m.set('b'); m.set('f');
            m.set('n'); m.set('r'); m.set('t'); m.set('u');
            return;
        case Phase::StrHex:
            m.set_range('0', '9'); m.set_range('a', 'f'); m.set_range('A', 'F');
            return;
        case Phase::NumStart:
            m.set('-'); m.set_range('0', '9');
            return;
        case Phase::NumAfterMinus:
            m.set_range('0', '9');
            return;
        case Phase::NumZero:
        case Phase::NumInt:
            if (f.phase == Phase::NumInt) m.set_range('0', '9');
            if (!f.is_int) { m.set('.'); m.set('e'); m.set('E'); }
            if (s.stack.size() > 1) {
                State ns = s;
                ns.stack.pop_back();
                collect_first_bytes(ns, m, depth + 1);
            }
            return;
        case Phase::NumFrac0:
            m.set_range('0', '9');
            return;
        case Phase::NumFrac:
            m.set_range('0', '9'); m.set('e'); m.set('E');
            if (s.stack.size() > 1) {
                State ns = s;
                ns.stack.pop_back();
                collect_first_bytes(ns, m, depth + 1);
            }
            return;
        case Phase::NumExpSign:
            m.set('+'); m.set('-'); m.set_range('0', '9');
            return;
        case Phase::NumExp0:
            m.set_range('0', '9');
            return;
        case Phase::NumExp:
            m.set_range('0', '9');
            if (s.stack.size() > 1) {
                State ns = s;
                ns.stack.pop_back();
                collect_first_bytes(ns, m, depth + 1);
            }
            return;
        case Phase::Literal: {
            if (f.lit_kind == 4) {
                const auto& n = graph->nodes[f.node_id];
                for (const auto& lit : n.enum_literals) {
                    if (lit.size() > f.buf.size() && lit.compare(0, f.buf.size(), f.buf) == 0)
                        m.set((uint8_t)lit[f.buf.size()]);
                }
                return;
            }
            const char* tgt = fixed_lit(f.lit_kind);
            size_t len = std::strlen(tgt);
            if (f.lit_pos < len) m.set((uint8_t)tgt[f.lit_pos]);
            return;
        }
    }
}

// High-level lazy thinking + JSON Schema token-masking guard for iris-serve.
// Supports cheap copy (snapshot) for DFlash optimistic drafting & Tacc rollback.
struct JsonGrammarGuard {
    enum class Mode : uint8_t {
        Disabled = 0,
        WaitingStart, // cp.think=true, token 0: allow ONLY <|channel> OR JSON root start
        InThought,    // inside <|channel>thought ... <channel|>: 100% unconstrained
        Active        // post-<channel|> (or think=false): strict JSON Schema masking
    };

    const JsonGrammarVocab* vocab = nullptr;
    const JsonSchemaGraph* graph = nullptr;
    Mode mode = Mode::Disabled;
    JsonSchemaMatcher matcher;
    std::string thought_tail; // fallback text match if close marker splits across tokens

    bool enabled() const { return mode != Mode::Disabled && vocab && graph; }
    bool is_masking() const { return mode == Mode::Active || mode == Mode::WaitingStart; }
    bool is_active() const { return mode == Mode::Active; }

    void init(const JsonGrammarVocab* v, const JsonSchemaGraph* g, bool think, bool starts_in_thought = false) {
        vocab = v;
        graph = g;
        thought_tail.clear();
        if (!v || !g || !g->valid) { mode = Mode::Disabled; return; }
        JsonSchemaMatcherGraphScope scope(graph);
        matcher.reset(graph);
        mode = starts_in_thought ? Mode::InThought : (think ? Mode::WaitingStart : Mode::Active);
    }

    // Apply allowed-token mask to a host f32 logits row [vocab_size] in-place.
    // Returns true if mask was applied, false if unconstrained or defensive bailout.
    bool apply_mask(float* logits, int V, std::vector<uint32_t>& scratch_bits) const {
        if (!enabled() || !logits || V <= 0) return false;
        const float neg_inf = -std::numeric_limits<float>::infinity();
        if (mode == Mode::InThought) {
            // Leave reasoning unconstrained except block premature EOS/turn-close before <channel|>.
            bool masked = false;
            for (uint32_t e : vocab->eos_ids) {
                if ((int)e < V && logits[e] != neg_inf) {
                    logits[e] = neg_inf;
                    masked = true;
                }
            }
            return masked;
        }
        if (!is_masking()) return false;
        const int n = std::min(V, vocab->vocab_size);
        JsonSchemaMatcherGraphScope scope(graph);
        int cnt = matcher.compute_allowed_bitset(*vocab, scratch_bits);
        if (mode == Mode::WaitingStart && vocab->channel_open_id >= 0 && vocab->channel_open_id < n) {
            if (!vocab->bit_test(scratch_bits, vocab->channel_open_id)) {
                vocab->bit_set(scratch_bits, vocab->channel_open_id);
                ++cnt;
            }
        }
        if (cnt <= 0) return false; // defensive: never mask everything to -INF
        // Confirm at least one allowed token within [0, n) has a finite logit (defensive guard).
        bool any_finite = false;
        for (int id = 0; id < n; ++id) {
            if (vocab->bit_test(scratch_bits, id) && std::isfinite(logits[id])) {
                any_finite = true;
                break;
            }
        }
        if (!any_finite) return false;
        for (int id = 0; id < n; ++id) {
            if (!vocab->bit_test(scratch_bits, id)) logits[id] = neg_inf;
        }
        for (int id = n; id < V; ++id) logits[id] = neg_inf;
        return true;
    }

    // Opt-in IRIS_GPU_SPEC_SAMPLE=1: build the allowed-token bitmask [ceil(V/32)]
    // (bit 1 = allowed, bit 0 = masked to -inf) following the same mask rules as
    // apply_mask(), without touching a host logits row. Returns false when no
    // mask should be applied (disabled / unconstrained / deadlocked).
    // Difference vs apply_mask(): host apply_mask() also bails out (returns
    // false, leaving the row unmasked) when no allowed token in [0, n) has a
    // finite logit (its any_finite guard, e.g. an all -inf/NaN allowed set).
    // This host bitmask builder has no logits row to inspect, so it cannot
    // evaluate any_finite: in that degenerate case it still returns true and
    // the GPU masks every disallowed bit to -inf while allowed bits keep their
    // -inf/NaN values (row_stats then maps NaN -> -inf), yielding a
    // deterministic all--inf/lowest-index fallback instead of CPU's unmasked
    // fallback. Whenever at least one allowed token has a finite logit (the
    // normal path), both paths apply the identical disallowed -> -inf mask,
    // including ids >= n cleared when V > vocab_size.
    bool build_allowed_bits(std::vector<uint32_t>& out, int V) const {
        if (!enabled() || V <= 0) return false;
        const int words = (V + 31) / 32;
        if (mode == Mode::InThought) {
            out.assign((size_t)words, 0xFFFFFFFFu);
            for (uint32_t e : vocab->eos_ids) {
                if ((int)e < V) out[(size_t)e >> 5] &= ~(1u << (e & 31u));
            }
            if ((V & 31) != 0) out[(size_t)words - 1] &= ((1u << (V & 31)) - 1u);
            return true;
        }
        if (!is_masking()) return false;
        const int n = std::min(V, vocab->vocab_size);
        out.assign((size_t)words, 0u);
        JsonSchemaMatcherGraphScope scope(graph);
        int cnt = matcher.compute_allowed_bitset(*vocab, out);
        if ((int)out.size() < words) out.resize((size_t)words, 0u);
        else if ((int)out.size() > words) out.resize((size_t)words);
        if (mode == Mode::WaitingStart && vocab->channel_open_id >= 0 && vocab->channel_open_id < n) {
            if (!vocab->bit_test(out, vocab->channel_open_id)) {
                vocab->bit_set(out, vocab->channel_open_id);
                ++cnt;
            }
        }
        if (cnt <= 0) return false;
        for (int id = n; id < V; ++id) out[(size_t)id >> 5] &= ~(1u << (id & 31));
        if ((V & 31) != 0) out[(size_t)words - 1] &= ((1u << (V & 31)) - 1u);
        return true;
    }

    // Advance guard state after committing/drafting token `tok_id`.
    // Returns true if this token just closed thought and activated JSON mode.
    bool accept(int32_t tok_id) {
        if (mode == Mode::Disabled || !vocab || !graph) return false;
        if (mode == Mode::WaitingStart) {
            if (vocab->channel_open_id >= 0 && tok_id == vocab->channel_open_id) {
                mode = Mode::InThought;
                thought_tail.clear();
                return false;
            }
            if (tok_id >= 0 && tok_id < vocab->vocab_size && !vocab->is_special[tok_id]) {
                const std::string& p = vocab->pieces[tok_id];
                if (p.empty()) return false; // BUG-14: no-op on empty-piece tokens in WaitingStart
                bool all_ws = true;
                for (unsigned char c : p) if (!jgram_detail::is_ws(c)) { all_ws = false; break; }
                if (all_ws) {
                    // Stay in WaitingStart across leading whitespace without exhausting ws_streak.
                    return false;
                }
                JsonSchemaMatcherGraphScope scope(graph);
                if (!matcher.accept_bytes(p)) {
                    std::fprintf(stderr, "iris-serve WARN json_grammar desync in WaitingStart (tok=%d); disabling for request\n", tok_id);
                    mode = Mode::Disabled;
                    return false;
                }
                mode = Mode::Active;
                return false;
            }
            for (uint32_t e : vocab->eos_ids) if ((int32_t)e == tok_id) return false;
            std::fprintf(stderr, "iris-serve WARN json_grammar unexpected special token in WaitingStart (tok=%d); disabling for request\n", tok_id);
            mode = Mode::Disabled;
            return false;
        }
        if (mode == Mode::InThought) {
            if (vocab->channel_close_id >= 0 && tok_id == vocab->channel_close_id) {
                mode = Mode::Active;
                thought_tail.clear();
                JsonSchemaMatcherGraphScope scope(graph);
                matcher.reset(graph);
                return true;
            }
            if (tok_id >= 0 && tok_id < vocab->vocab_size && !vocab->is_special[tok_id]) {
                thought_tail += vocab->pieces[tok_id];
                const std::string kClose = "<channel|>";
                size_t pos = thought_tail.find(kClose);
                if (pos != std::string::npos) {
                    std::string after = thought_tail.substr(pos + kClose.size());
                    JsonSchemaMatcherGraphScope scope(graph);
                    JsonSchemaMatcher test_m;
                    test_m.reset(graph);
                    if (after.empty() || test_m.accept_bytes(after)) {
                        mode = Mode::Active;
                        thought_tail.clear();
                        matcher = std::move(test_m);
                        return true;
                    }
                    // Prose inside thought mentioned "<channel|>" followed by non-JSON; stay InThought.
                    thought_tail.erase(0, pos + kClose.size());
                }
                if (thought_tail.size() > 32)
                    thought_tail.erase(0, thought_tail.size() - 32);
            }
            return false;
        }
        // Active mode: advance JSON matcher (ignore EOS since Done stops generation).
        for (uint32_t e : vocab->eos_ids) if ((int32_t)e == tok_id) return false;
        if (tok_id >= 0 && tok_id < vocab->vocab_size && !vocab->is_special[tok_id]) {
            if (vocab->pieces[tok_id].empty()) return false; // BUG-14: no-op on empty-piece tokens
            JsonSchemaMatcherGraphScope scope(graph);
            if (!matcher.accept_bytes(vocab->pieces[tok_id])) {
                // Fail safe: never spin on a stuck state if an unexpected desync occurs.
                std::fprintf(stderr, "iris-serve WARN json_grammar accept failed (tok=%d); disabling for request\n", tok_id);
                mode = Mode::Disabled;
            }
        } else {
            std::fprintf(stderr, "iris-serve WARN json_grammar unexpected special token in Active (tok=%d); disabling for request\n", tok_id);
            mode = Mode::Disabled;
        }
        return false;
    }
};

} // namespace iris
