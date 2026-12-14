from alisa.config import MODEL, build_client

PROMPT = "В двух предложениях объясни, какие данные нужны для выбора авиарейса."


def hello(client, prompt=PROMPT):
    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=8192,
        messages=[
            {
                "role": "system",
                "content": "Ты помогаешь учиться искать авиабилеты. Не выдумывай рейсы и цены.",
            },
            {"role": "user", "content": prompt},
        ],
    )
    if not response.choices or response.choices[0].finish_reason != "stop":
        raise ValueError("Ответ не завершён")
    message = response.choices[0].message
    if message.refusal or not message.content:
        raise ValueError("Нет ответа модели")
    return message.content


if __name__ == "__main__":
    print(hello(build_client()))
