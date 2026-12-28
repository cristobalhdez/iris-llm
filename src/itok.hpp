#pragma once
// Own C++ tokenizer for Gemma4 (tokenizer.json, BPE + byte_fallback), validated against reference libs.
#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>
#include "json.hpp"

namespace iris {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments; // JSON object text (OpenAI style)
};

struct ToolDef {
    std::string name;
    std::string description;
    Json parameters; // JSON Schema object (or Null)
};

struct ChatMessage {
    std::string role;    // "system", "developer", "user", "assistant" (or "model"), "tool"
    std::string content;
    std::vector<ToolCall> tool_calls; // assistant tool_calls
    std::string tool_call_id;         // role="tool"
    std::string name;                 // role="tool"
    std::string reasoning_content;    // optional assistant reasoning_content
};

class Tokenizer {
public:
    std::unordered_map<std::string, int32_t> vocab;
    std::vector<std::string> id_to_piece;
    std::unordered_map<std::string, int32_t> merge_rank;
    struct Added { std::string content; int32_t id; };
    std::vector<Added> added; // sorted by content length desc
    bool byte_fallback = true;
    bool fuse_unk = true;
    int32_t unk_id = 3;
    int32_t bos_id = 2;
    int32_t eos_id = 1;

    void load(const std::string& tokenizer_json_path);

    // Encode raw text (no chat template). Special/added tokens appearing in text are matched.
    std::vector<int32_t> encode(const std::string& text) const;

    // Decode ids to text (Replace ▁->space, ByteFallback, Fuse).
    std::string decode(const std::vector<int32_t>& ids) const;

    // Render the Gemma4/Nemotron chat template (tools + text; no vision).
    // Supports system/user/assistant/tool turns, tool declarations, multi-turn
    // assistant.tool_calls + role:"tool" responses, and enable_thinking; matches
    // chat_template.jinja (validated against the model Jinja template / llama-server).
    std::string render_chat(const std::vector<ChatMessage>& msgs, bool enable_thinking,
                            bool add_generation_prompt = true,
                            const std::vector<ToolDef>& tools = {},
                            bool preserve_thinking = false) const;

    static std::string trim_copy(const std::string& s);
    static std::string strip_thinking(const std::string& s);

private:
    std::vector<int32_t> bpe_encode_segment(const std::string& normalized) const;
    void add_piece(const std::string& tok, int32_t id);
};

} // namespace iris
