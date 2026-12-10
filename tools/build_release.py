"""Build an allowlisted standalone source archive, without reading participant data."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = (
    'README.md', 'config.py', 'requirements.txt', 'requirements-dev.txt',
    'requirements-optional.txt', '.env.example', '.gitignore', '.dockerignore',
    'pytest.ini', 'LICENSE', 'CITATION.cff',
)
SOURCE_TREES = {
    'api': {'.py', '.html', '.css', '.js'}, 'model': {'.py'}, 'llm': {'.py'},
    'tests': {'.py'}, 'tools': {'.py'}, 'docs': {'.md'},
}
EXPLICIT_FILES = (
    'rag/__init__.py', 'rag/pubmed.py', 'rag/vectordb.py',
    'rag/knowledge_base/ffr_neurodev_notes.md',
    'assets/global_artifact_ceiling.json',
    'docker/Dockerfile.api', 'docker/Dockerfile.vllm', 'docker/docker-compose.yml',
    '.github/workflows/tests.yml',
)


def source_files(root=ROOT):
    paths = {root / name for name in (*ROOT_FILES, *EXPLICIT_FILES) if (root / name).is_file()}
    for folder, extensions in SOURCE_TREES.items():
        paths.update(p for p in (root / folder).rglob('*')
                     if p.is_file() and p.suffix in extensions
                     and '__pycache__' not in p.parts)
    # Never follow symlinks to artifacts outside the release root.
    for path in sorted(paths):
        relative = path.relative_to(root)
        if any((root / Path(*relative.parts[:i])).is_symlink() for i in range(1, len(relative.parts) + 1)):
            raise ValueError(f'Refusing symlink in release: {relative}')
        yield path


def build_release(root=ROOT):
    root = Path(root).resolve()
    output = root / 'dist' / 'MedFunction-source.zip'
    output.parent.mkdir(exist_ok=True)
    files = list(source_files(root))
    manifest = {}
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            name = path.relative_to(root).as_posix()
            data = path.read_bytes()
            manifest[name] = hashlib.sha256(data).hexdigest()
            # Stable timestamps make identical source produce an identical archive.
            info = zipfile.ZipInfo(f'MedFunction/{name}', date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
        info = zipfile.ZipInfo('MedFunction/SOURCE_MANIFEST.json', date_time=(2020, 1, 1, 0, 0, 0))
        archive.writestr(info, json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print(f'Built {output.name}: {len(files)} source files plus SHA-256 manifest ({output.stat().st_size:,} bytes).')
    if not (root / 'LICENSE').exists():
        print('Publication pending: authors must select a license and approve aggregate-data provenance.')
    return output


if __name__ == '__main__':
    build_release()
