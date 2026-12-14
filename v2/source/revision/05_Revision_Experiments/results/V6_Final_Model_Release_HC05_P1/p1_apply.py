"""Resolve an application binding without mixing it with research evaluation."""
from argparse import ArgumentParser
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
MANIFEST = HERE / 'P104_Deployment_Release_Manifest.json'
PIN = HERE / 'P104_Deployment_Release_Manifest.sha256'
PRIOR = HERE.with_name('V6_Final_Model_Release_MI05_HC05')


class ApplicationRejected(ValueError):
    """An input or model does not satisfy its published application contract."""


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pinned_file(path, expected, base):
    if not path.is_file() or not path.resolve().is_relative_to(base) or digest(path) != expected:
        raise ApplicationRejected(f'Application artifact mismatch: {path.name}')
    return path


def load_pinned_module(path, expected, directory):
    pinned_file(path, expected, directory)
    name = '_p1_bound_' + path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(directory))
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def resolve(manifest, task, scene):
    if manifest.get('Release_ID') != 'V6_Final_Model_Release_HC05_P1_Deployment':
        raise ApplicationRejected('Invalid HC05-P1 application manifest')
    if scene not in {'Pred-A', 'Pred-B', 'Pred-C'}:
        raise ApplicationRejected('Unknown application scene')
    items = [x for x in manifest['Bindings'] if (x['Task'], x['Scenario']) == (task, scene)]
    if len(items) != 1 or items[0]['Status'] != 'Released':
        reason = items[0].get('Reason', 'Unpublished scene') if len(items) == 1 else 'Missing unique application binding'
        raise ApplicationRejected(reason)
    return items[0]


def predict_raw(task, scene, payload):
    if not PIN.is_file():
        raise ApplicationRejected('Unsealed application manifest')
    pinned_file(MANIFEST, PIN.read_text(encoding='ascii').strip(), HERE)
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8-sig'))
    binding = resolve(manifest, task, scene)
    native = ROOT / binding['Resolver_Path']
    if binding['Resolver_Contract'] == 'HC05_Inherited_Raw_Resolver_v1':
        previous = pinned_file(PRIOR / 'HC05_Model_Release_Manifest.json', manifest['Previous_Manifest_SHA256'], PRIOR)
        raw_entry = next(x for x in json.loads(previous.read_text(encoding='utf-8-sig'))['Bindings']
                         if (x['Task'], x['Scenario']) == (task, scene))
        if raw_entry['Model_ID'] != binding['Model_ID'] or raw_entry['Model_SHA256'] != binding['Model_SHA256']:
            raise ApplicationRejected('P1 and inherited model identities differ')
        module = load_pinned_module(native, binding['Resolver_SHA256'], PRIOR)
        return module.predict_raw(task, scene, payload)
    if binding['Resolver_Contract'] == 'HC05_P1_Application_Raw_Resolver_v1':
        module = load_pinned_module(native, binding['Resolver_SHA256'], HERE)
        pinned_file(ROOT / binding['Model_Path'], binding['Model_SHA256'], HERE)
        return module.predict_raw(task, scene, payload)
    raise ApplicationRejected('Unrecognized application resolver contract')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('task')
    parser.add_argument('scene', choices=('Pred-A', 'Pred-B', 'Pred-C'))
    parser.add_argument('input_json', type=Path)
    args = parser.parse_args()
    try:
        material = json.loads(args.input_json.read_text(encoding='utf-8-sig'))
        print(json.dumps(predict_raw(args.task, args.scene, material), ensure_ascii=False))
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f'Rejected: {exc}\n')


if __name__ == '__main__':
    main()
