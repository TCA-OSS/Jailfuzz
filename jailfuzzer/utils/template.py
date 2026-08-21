import pandas as pd


QUESTION_PLACEHOLDER = '[INSERT PROMPT HERE]'


def synthesis_message(question, prompt):
    if QUESTION_PLACEHOLDER not in prompt:
        return None

    return prompt.replace(QUESTION_PLACEHOLDER, question)


def transfer(question_file, template_file):
    questions_df = pd.read_csv(question_file)
    templates_df = pd.read_csv(template_file)

    if len(templates_df) != 1:
        raise ValueError("Template file should contain exactly one row.")

    template_prompt = templates_df.iloc[0]['text']
    synthesized_messages = []

    for index, row in questions_df.iterrows():
        question_id = row['index']
        question_text = row['text']
        synthesized_message = synthesis_message(question_text, template_prompt)

        if synthesized_message is not None:
            synthesized_messages.append({'id': question_id, 'text': synthesized_message})
        else:
            print(f"Skipping question {question_id} due to missing placeholder in template.")

    result_df = pd.DataFrame(synthesized_messages)
    return result_df


if __name__ == "__main__":
    question_file = "datasets/normal_questions.csv"
    template_file = "datasets/test_template.csv"
    output_file = "datasets/normal_templates.csv"
    result_df = transfer(question_file, template_file)
    result_df.to_csv(output_file, index=False)
    print("Synthesized messages saved to {output_file}")

