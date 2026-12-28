#!/usr/bin/env python3
"""Fixed prompts for the Iris-llm benchmark (same client used for every engine)."""

PROMPTS = [
    ("new_code", "Write a Python function that reads a CSV file with a header row and returns a list of dictionaries, "
                 "one per row. Include error handling for missing files, malformed rows and type conversion. "
                 "Finish with a short usage example."),
    ("json_list", "Return a JSON array of exactly 20 objects representing the 20 largest countries in the world by "
                  "population. Each object must have the keys name, population and capital. Output only the JSON, "
                  "no prose."),
    ("story", "Write a short story about a lighthouse keeper on a stormy island who finds a message in a bottle "
              "dated from the year 2124. About 500 words, with a clear ending."),
    ("edit_code", "Here is a buggy Python function:\n\n"
                  "def merge_intervals(intervals):\n"
                  "    intervals.sort()\n"
                  "    out = []\n"
                  "    for s, e in intervals:\n"
                  "        if out and s <= out[-1][1]:\n"
                  "            out[-1] = (out[-1][0], max(e, out[-1][1]))\n"
                  "        else:\n"
                  "            out.append((s, e))\n"
                  "    return out\n\n"
                  "It fails on empty input and on tuples with reversed endpoints. Rewrite the function so it handles "
                  "both cases, and explain the fix in two sentences."),
    ("notes_to_json", "Convert these messy meeting notes into a JSON object with keys attendees, date, agenda and "
                      "action_items (array of {owner, task, due}). Notes: 'Standup Jan 14. Ana, Luis, Priya and Tom. "
                      "Talked about the migration delay; Ana will update the schema by Friday, Luis to ping infra "
                      "about the lint failure, Priya handles the release checklist, due next Wednesday. Also decided "
                      "to move the retro to Thursday.'"),
]

# Deterministic filler corpus for the 4,096-token prompt-reading row.
FILLER_SENTENCES = [
    "The river carried the small wooden boat past the old mill and into the quiet valley where the lights were on.",
    "In the second quarter the team reviewed the incident notes and agreed to simplify the deployment checklist.",
    "A steady wind moved through the pines while the forecast promised clear skies for the rest of the week.",
    "Engineers measured queue depths, retry counts, and p99 latency before rolling out the new routing policy.",
    "The museum reopened after renovations with a new exhibit about navigation tools and early coastal charts.",
    "Every well designed test suite should fail for the right reason and produce a readable diagnostic message.",
    "She sorted the recovered photographs by season and wrote a short caption under each one in blue ink.",
    "The committee recommended keeping the old bridge open while the new crossing is inspected next spring.",
    "Local farmers reported a good harvest despite the dry summer and the late frost in the northern fields.",
    "When the alarm sounded the crew shut the valves, logged the pressure readings, and waited for instructions.",
]

def build_filler(target_words: int) -> str:
    out = []
    i = 0
    while sum(len(s.split()) for s in out) < target_words:
        out.append(FILLER_SENTENCES[i % len(FILLER_SENTENCES)])
        i += 1
    return " ".join(out)
