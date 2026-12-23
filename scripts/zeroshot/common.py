"""Shared bits for the zero-shot evaluation (no ultralytics / transformers import here)."""
import json
from pathlib import Path

NAMES = ['Plastic_Buoy', 'Rope', 'PET_Bottle', 'Net', 'Metal', 'Styrofoam_Piece', 'Glass', 'Plastic_ETC',
         'Styrofoam_Buoy', 'Plastic_Buoy_China', 'Styrofoam_Box']

# Prompt sets: each class -> list of English prompts (several prompts are merged back into one class + NMS).
PROMPTS = {
    # A: the dataset class names, written as plain English
    'plain': {
        'Plastic_Buoy': ['plastic buoy'],
        'Rope': ['rope'],
        'PET_Bottle': ['PET bottle'],
        'Net': ['net'],
        'Metal': ['metal'],
        'Styrofoam_Piece': ['styrofoam piece'],
        'Glass': ['glass'],
        'Plastic_ETC': ['plastic'],
        'Styrofoam_Buoy': ['styrofoam buoy'],
        'Plastic_Buoy_China': ['chinese plastic buoy'],
        'Styrofoam_Box': ['styrofoam box'],
    },
    # B: descriptive prompts written after looking at GT crops (colour / shape as seen from a drone)
    'desc': {
        'Plastic_Buoy': ['round orange plastic fishing float', 'yellow plastic buoy'],
        'Rope': ['tangled rope', 'coil of rope on the beach'],
        'PET_Bottle': ['clear plastic water bottle'],
        'Net': ['fishing net', 'green fishing net in water'],
        'Metal': ['aluminum drink can', 'crushed metal can'],
        'Styrofoam_Piece': ['broken white styrofoam fragment'],
        'Glass': ['brown glass bottle', 'green glass bottle'],
        'Plastic_ETC': ['plastic container', 'plastic bag', 'plastic cup'],
        'Styrofoam_Buoy': ['white cylindrical styrofoam float'],
        'Plastic_Buoy_China': ['black round plastic buoy'],
        'Styrofoam_Box': ['white styrofoam box'],
    },
}


def prompt_list(name):
    """-> (prompts, class index per prompt)"""
    prompts, cls = [], []
    for c, cname in enumerate(NAMES):
        for p in PROMPTS[name][cname]:
            prompts.append(p)
            cls.append(c)
    return prompts, cls


def image_list(list_file, n):
    lines = [l for l in Path(list_file).read_text(encoding='utf-8').split('\n') if l.strip()]
    return lines[:n] if n else lines


def write_preds(out, records):
    with open(out, 'w', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(r) + '\n')


def read_preds(path):
    return {r['img']: r for r in map(json.loads, Path(path).read_text(encoding='utf-8').splitlines())}
