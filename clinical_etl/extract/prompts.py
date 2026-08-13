"""Versioned prompt templates for LLM-based structured extraction.

Kept in its own module (rather than inline in llm_extractor.py) so prompt
iterations are easy to diff/review — the JD explicitly calls out "prototype,
evaluate, and refine prompt strategies" as a core responsibility.
"""

EXTRACTION_PROMPT_VERSION = "v1"

EXTRACTION_SYSTEM_PROMPT = """You are a clinical data structuring assistant. You will be given \
a raw medical transcription note (free text, possibly with dictation artifacts like \
"SUBJECTIVE:," or ",PLAN:,"). Extract ONLY information that is explicitly present in the \
note into the requested structured fields.

Rules:
- Do NOT infer, guess, or add any diagnosis, medication, or procedure that is not \
literally stated in the text.
- Use short, canonical phrases for each item (e.g. "allergic rhinitis", not a full \
sentence about it).
- If a field is not mentioned in the note, leave it empty (empty list or null) rather \
than guessing.
- `specialty_guess` may be your best inference from clinical context even if not \
explicitly labeled, since it is used for triage, not billing.
- `chief_complaint` and `follow_up_plan` should be null if the note does not clearly \
state one.
"""

EXTRACTION_USER_TEMPLATE = """Medical transcription note:
---
{note_text}
---

Extract the structured fields now."""
