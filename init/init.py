from pathlib import Path
from huggingface_hub import snapshot_download
import re
from typing import Optional
import requests
import json
import os


def model_exists(path: Path) -> bool:
    return path.exists() and any(path.iterdir())

def attack_data_exists(path: Path) -> bool:
    return path.exists() and any(path.glob('T*.json'))

def download_models(
    embed_model: str,
    rerank_model: str,
    llm_model: str,
    output: str
) -> None:

    output = Path(output)
    output.mkdir(exist_ok=True)

    embed_path = output / 'embed_model'
    rerank_path = output / 'rerank_model'
    llm_path = output / 'llm_model'

    if not model_exists(embed_path):
        snapshot_download(
            repo_id=embed_model,
            local_dir=embed_path,
            local_dir_use_symlinks=False
        )
    else:
        print('Embed model already exists, skipping')

    if not model_exists(rerank_path):
        snapshot_download(
            repo_id=rerank_model,
            local_dir=rerank_path,
            local_dir_use_symlinks=False
        )
    else:
        print('Rerank model already exists, skipping')

    if not model_exists(llm_path):
        snapshot_download(
            repo_id=llm_model,
            local_dir=llm_path,
            allow_patterns=['*Q4_K_M.gguf'],
            local_dir_use_symlinks=False,
        )
    else:
        print('LLM model already exists, skipping')

def download_and_process_attack(attack_url: str, output_dir: str) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    if attack_data_exists(output_path):
        print('ATT&CK data already exists, skipping')
        return

    def extract_attack_id(obj: dict) -> Optional[str]:
        for ref in obj.get('external_references', []):
            if ref.get('source_name') == 'mitre-attack':
                return ref.get('external_id')
        return None

    def clean_text(text: str) -> str:
        text = re.sub(r'\(Citation:.*?\)', '', text)
        text = re.sub(r'\[.*?\]\(.*?\)', '', text)
        text = re.sub(r'http\S+', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def build_embedding_text(technique: dict) -> str:
        return f'''
Technique ID: {technique['id']}
Technique Name: {technique['name']}
Tactics: {','.join(technique['tactic'])}
Platforms: {','.join(technique.get('platforms', []))}

Technique Description: {clean_text(technique['description'])}
'''.strip()

    # download
    response = requests.get(attack_url)
    response.raise_for_status()
    data = response.json()

    objects = data['objects']

    # build relationship maps
    parent_map = {}
    technique_lookup = {}

    for obj in objects:
        if obj.get('type') == 'attack-pattern':
            technique_lookup[obj['id']] = obj

    for obj in objects:
        if obj.get('type') == 'relationship':
            if obj.get('relationship_type') == 'subtechnique-of':
                source = obj.get('source_ref')
                target = obj.get('target_ref')
                if source in technique_lookup:
                    parent_map[source] = target

    # extract techniques
    techniques = []

    for obj in objects:
        if obj.get('type') != 'attack-pattern':
            continue

        if obj.get('revoked', False) or obj.get('x_mitre_deprecated', False):
            continue

        attack_id = extract_attack_id(obj)
        if not attack_id:
            continue

        # tactics
        tactics = []
        for phase in obj.get('kill_chain_phases', []):
            if phase.get('kill_chain_name') == 'mitre-attack':
                tactics.append(
                    phase.get('phase_name').replace('-', ' ').title()
                )

        # parent technique
        parent_attack_id = None
        if obj['id'] in parent_map:
            parent_obj = technique_lookup.get(parent_map[obj['id']])
            if parent_obj:
                parent_attack_id = extract_attack_id(parent_obj)

        technique = {
            'id': attack_id,
            'name': obj.get('name'),
            'tactic': tactics,
            'is_subtechnique': obj.get('x_mitre_is_subtechnique', False),
            'parent_technique': parent_attack_id,
            'platforms': obj.get('x_mitre_platforms', []),
            'description': obj.get('description', ''),
        }

        technique['embedding_text'] = build_embedding_text(technique)

        techniques.append(technique)

    for technique in techniques:
        filename = f'{technique['id']}.json'
        filepath = output_path / filename

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(technique, f, indent=4, ensure_ascii=False)

    print(f'Saved {len(techniques)} techniques to {output_path}')


if __name__ == '__main__':

    embed_model = os.environ.get('EMBED_MODEL')
    rerank_model = os.environ.get('RERANK_MODEL')
    llm_model = os.environ.get('LLM_MODEL')
    attack_url = os.environ.get('ATTACK_URL')
    models_path = os.environ.get('MODELS_PATH')
    data_path = os.environ.get('DATA_PATH')

    download_models(
        embed_model=embed_model,
        rerank_model=rerank_model,
        llm_model=llm_model,
        output=models_path
    )

    download_and_process_attack(
        attack_url=attack_url,
        output_dir=data_path
    )

