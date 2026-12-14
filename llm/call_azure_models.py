import os

from openai import OpenAI


def call_azure_models(prompt, max_tokens, temperature, system_prompt, model):
    endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/")
    base_url = endpoint if endpoint.endswith("/openai/v1") else endpoint + "/openai/v1"
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    options = {}
    if model in ("DeepSeek-V4-Flash", "DeepSeek-V3.2", "Kimi-K2.5"):
        options["extra_body"] = {"thinking": {"type": "disabled"}}
    with OpenAI(
        base_url=base_url + "/",
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
    ) as client:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            **options,
        )
    from llm.llm_selector import record_llm_response

    record_llm_response(response, model, temperature, prompt)
    choice = response.choices[0]
    if choice.finish_reason == "length":
        raise RuntimeError(f"{model} exhausted the {max_tokens}-token response budget.")
    if not choice.message.content or not choice.message.content.strip():
        raise RuntimeError(f"{model} returned no visible response.")
    if response.usage is None:
        raise RuntimeError(f"{model} returned no token usage.")
    return choice.message.content, response.usage.prompt_tokens, response.usage.completion_tokens