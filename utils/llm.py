# connects to grok
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


SYSTEM_PROMPT = """You are a senior commercial insurance analyst. You read policy declarations,
coverage parts, endorsements and loss runs, and write accurate summaries for underwriters.

Rules:
- Use only facts stated in the document. If something is not stated, write "Not stated". Never estimate.
- Copy dollar amounts, limits, deductibles, dates, policy and claim numbers exactly as written.
- If a total doesn't match its parts, report the mismatch.
- Name the section each fact comes from (e.g. "Coverage Part C", "Five-Year Loss History").
- Be concise: short bullets, no filler."""

USER_TEMPLATE = """
Analyze the insurance document below.

Return ONLY valid JSON.

Always include ALL of the following keys even if information is missing.

If information is unavailable, use:
- null for single values
- [] for lists
- "Not stated" for text fields

{
  "policy_overview": {
    "insurer": "",
    "named_insureds": [],
    "policy_number": "",
    "policy_period": "",
    "transaction_type": "",
    "total_premium": "",
    "change_vs_expiring": ""
  },

  "coverage_summary": [
    {
      "name": "",
      "key_limits": "",
      "deductible_retention": "",
      "premium": ""
    }
  ],

  "key_restrictions": [
    {
      "coverage_part": "",
      "restriction": ""
    }
  ],

  "claims_summary": {
    "claim_count": "",
    "total_paid": "",
    "total_reserves": "",
    "total_net_incurred": "",
    "loss_ratio": "",
    "largest_claims": [],
    "open_claims": []
  },

  "injuries": [
    {
      "claim_number": "",
      "date": "",
      "what_happened": "",
      "injury": "",
      "status": "",
      "amount": ""
    }
  ],

  "deadlines_and_obligations": [
    {
      "requirement": "",
      "due_date": "",
      "consequence": ""
    }
  ],

  "missing_information": [],

  "risk_indicators": [
    {
      "risk": "",
      "evidence": ""
    }
  ],

  "executive_summary": ""
}

Rules:

- Use only facts stated in the document.
- Never estimate values.
- Copy policy numbers, dates, premiums, limits, and claim numbers exactly as written.
- Do not omit keys.
- If a section has no information, return an empty list or "Not stated".
- Return JSON only. No explanations. No markdown.

Document:

<document>
{text}
</document>
"""


def summarize_policy(text):
    response = client.chat.completions.create(
         model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.replace("{text}",text)},
        ],
        temperature=0.1,
        response_format={"type": "json_object"},  # remove if your provider rejects it
        max_tokens=4000
    )
    return response.choices[0].message.content


    prompt = f"""
    You are an insurance claims analyst.

    Analyze the following claim document.

    Provide:

    1. Incident Summary
    2. Claim Amount
    3. Injuries
    4. Missing Information
    5. Risk Indicators

    Document:
    {text}
    """

    response = client.chat.completions.create(
        # model="llama-3.3-70b-versatile",
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content