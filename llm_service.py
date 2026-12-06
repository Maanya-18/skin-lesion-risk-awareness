import os
from textwrap import dedent


def generate_explanation(class_code, class_name, confidence, history=""):
    """
    Generates general educational information only.
    The model output is uncertain and must never be treated as a diagnosis.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return (
            "**LLM is not configured yet.** Add your API key to the environment "
            "to enable generated explanations.\n\n"
            f"- Model-predicted dataset category: **{class_name} ({class_code})**\n"
            f"- Model confidence: **{confidence * 100:.1f}%**\n\n"
            "This is an experimental model output, not a diagnosis. A qualified "
            "dermatologist should assess any concerning or changing lesion."
        )

    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        prompt = dedent(f"""
        You are an educational skin-health information assistant for a student
        prototype. You are not a doctor and must not diagnose, prescribe, or
        claim that a specific cure or recovery timeline can be determined.

        A separate image classifier returned:
        - Dataset category code: {class_code}
        - Dataset category name: {class_name}
        - Model confidence: {confidence * 100:.1f}%

        User-provided previous history (may be incomplete or inaccurate):
        {history[:2500] if history else "No previous history supplied."}

        Write a concise, cautious explanation with:
        1. What the predicted dataset category generally refers to.
        2. A clear statement that this prediction is not a diagnosis.
        3. General prevention and skin-health habits, without claiming they treat
           or cure the predicted condition.
        4. Why and when a qualified dermatologist should be consulted.
        5. A note that the user should not start, stop, or change treatment based
           on this application.

        Do not infer a diagnosis from the history. Do not provide medication
        names, dosages, treatment plans, or an exact cure/recovery timeline.
        If the predicted category is melanoma or another potentially serious
        category, clearly recommend prompt professional medical assessment.
        Use accessible language.
        """).strip()

        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[
                {
                    "role": "system",
                    "content": "Provide cautious, general health education. Never diagnose or prescribe.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        content = response.choices[0].message.content
        return content or "The language model returned an empty response."
    except Exception as exc:
        return (
            "The LLM request could not be completed. Check your API key, internet "
            f"connection and package configuration. Technical detail: {exc}"
        )
