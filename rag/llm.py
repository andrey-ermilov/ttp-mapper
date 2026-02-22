import requests
from typing import List, Dict


class LLMServer:
    def __init__(
        self,
        server_url: str,
        temperature: float = 0.1,
        timeout: int = 180
    ):
        self.server_url = server_url
        self.temperature = temperature
        self.timeout = timeout

    def build_prompt(self, query: str, top_candidates: List[Dict]) -> str:
        context_block = ''

        for i, cand in enumerate(top_candidates, 1):
            context_block += (
                f'\nTechnique #{i}\n'
                f'ID: {cand.get('id')}\n'
                f'NAME: {cand.get('name')}\n'
                f'{cand.get('embedding_text')}\n'
            )

        return f'''
You are a cybersecurity expert.

User query:
{query}

Below are candidate techniques:
{context_block}

Task:
1. Select the single best technique that matches the query.
2. Return answer STRICTLY in this format, using as few tokens as possible:

ID: <id>
NAME: <name>
CONFIDENCE: <0-100>
EXPLANATION: <short explanation, 1-3 sentences only>

Important:
- If evidence is insufficient for a specific sub-technique, choose the more general one.
- Do not add any extra text, commentary, or notes.
- Do not explain step by step.
- Keep the explanation concise and precise.
'''.strip()

    def parse_response(self, text: str) -> Dict:
        result = {}

        for line in text.splitlines():
            if ':' in line:
                key, value = line.split(':', 1)
                result[key.strip().lower()] = value.strip()

        if 'id' not in result or 'name' not in result:
            raise ValueError('Invalid LLM format')

        return {
            'id': result.get('id'),
            'name': result.get('name'),
            'confidence': int(result.get('confidence', 0)),
            'explanation': result.get('explanation', '')
        }

    def call_llm(self, prompt: str) -> str:
        payload = {
            'model': 'default',
            'prompt': prompt,
            'temperature': self.temperature,
            'stop': ['</s>']
        }

        response = requests.post(
            self.server_url,
            json=payload,
            timeout=self.timeout
        )

        response.raise_for_status()

        data = response.json()
        return data['choices'][0]['text'].strip()

    def process_query(
        self,
        query: str,
        top_candidates: List[Dict]
    ) -> Dict:

        prompt = self.build_prompt(query, top_candidates)
        text_output = self.call_llm(prompt)

        try:
            return self.parse_response(text_output), text_output

        except Exception as e:
            print(f'[LLM ERROR] {e}')
            return self.fallback(top_candidates), None

    def fallback(self, top_candidates: List[Dict]) -> Dict:
        cand = top_candidates[0]

        return {
            'id': cand.get('id', 'unknown'),
            'name': cand.get('name', 'unknown'),
            'confidence': 0,
            'explanation': 'Fallback: returned top FAISS candidate'
        }