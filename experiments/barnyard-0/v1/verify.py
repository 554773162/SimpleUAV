"""Check this archive without a model, network access, or third-party packages."""
import base64
import csv
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'SimpleUAV-calibration-test-qa1lxO7U'
OFF = ROOT / 'Barnyard0-offline-7Isa6CUG'
EP = RUN / 'barnyard-0/results/episode_0000'
VIEWS = ('front', 'left', 'right', 'down')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def jsonl(name):
    return [json.loads(line) for line in (EP / name).read_bytes().splitlines()]


def verify_files():
    rows = (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    for row in rows:
        expected, name = row.split('  ', 1)
        check(sha((ROOT / name).read_bytes()) == expected, name)
    print(f'{len(rows)} files match SHA256SUMS')


def verify_episode(obs):
    check(obs.testzip() is None, 'observations.zip CRC')
    paths = {f'{i:04}/{part}' for i in range(68)
             for part in ['depth.npz', 'cameras.json', *(c+'.jpg' for c in VIEWS)]}
    check(len(obs.namelist()) == len(paths) and set(obs.namelist()) == paths, 'incomplete observation')
    for i in range(68):
        meta = json.loads(obs.read(f'{i:04}/cameras.json'))
        check(set(meta) == set(VIEWS), f'camera names at {i}')
        with obs.open(f'{i:04}/depth.npz') as data, zipfile.ZipFile(data) as depth:
            check(set(depth.namelist()) == {v+'.npy' for v in VIEWS}, f'depth names at {i}')
            check(depth.testzip() is None, f'depth CRC at {i}')
    check([r['iteration'] for r in jsonl('decisions.jsonl')] == list(range(67)), 'decision indices')
    check(jsonl('tools.jsonl')[-1]['iteration'] == 67, 'last tool iteration')
    check([x['iteration'] for x in jsonl('trajectory.jsonl')
           if x['event']=='decision_observation'] == list(range(68)), 'observation indices')
    print('68 four-camera RGB-D observations, 67 completed decision records')


def verify_tests(obs, evidence):
    check(evidence.testzip() is None, 'evidence.zip CRC')
    prov = json.loads((OFF/'provenance.json').read_bytes())
    check(prov['version'] == (RUN/'commit.txt').read_text().strip(), 'source version')
    check(sha((OFF/prov['source']).read_bytes()) == prov['original'], 'reference PNG')
    check(sha((OFF/'inputs/ref.jpg').read_bytes()) == prov['reference'], 'model reference')
    for i, row in prov['frames'].items():
        for cam in VIEWS:
            check(sha(obs.read(f'{int(i):04}/{cam}.jpg')) == row['images'][f'{i}-{cam}.jpg'], (i, cam))

    def get_image(name):
        if name == 'inputs/ref.jpg':
            return (OFF/name).read_bytes()
        if name.startswith('marks/'):
            return evidence.read(name)
        m = re.fullmatch(r'inputs/(\d+)-(front|left|right|down)\.jpg', name)
        check(m, name)
        return obs.read(f'{int(m[1]):04}/{m[2]}.jpg')

    with (OFF/'results.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    check(Counter(r['experiment'] for r in rows) == {'E1':9, 'E2':16, 'E3':16}, 'test groups')
    check(len({r['test'] for r in rows}) == len(rows), 'duplicate test IDs')
    for row in rows:
        test = row['test']
        d = json.loads(evidence.read(f'design/{test}.json'))
        r = json.loads(evidence.read(f'responses/{test}.json'))
        message = [{'type':'text', 'text':d['question']}]
        hashes = []
        for label, name in d['photos']:
            data = get_image(name)
            hashes.append(sha(data))
            url = 'data:image/jpeg;base64,' + base64.b64encode(data).decode('ascii')
            message.extend([{'type':'text','text':label}, {'type':'image_url','image_url':{'url':url}}])
        body = dict(r['settings'], messages=[{'role':'user', 'content':message}])
        answer = r['response']['choices'][0]
        check(d['name'] == r['name'] == test and hashes == r['input_sha256'], test+' images')
        check(sha(json.dumps(body,ensure_ascii=False).encode()) == r['body_sha256'], test+' request')
        check(d['question'] == row['question'] and answer['message']['content'] == row['response']
              and answer['finish_reason'] == row['finish'], test+' answer')
    print(f'{len(rows)} model requests and answers match the published records')


if __name__ == '__main__':
    verify_files()
    with zipfile.ZipFile(EP/'observations.zip') as obs, zipfile.ZipFile(OFF/'evidence.zip') as evidence:
        verify_episode(obs)
        verify_tests(obs, evidence)
