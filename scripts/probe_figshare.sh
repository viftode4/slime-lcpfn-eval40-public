set -e
curl -s https://api.figshare.com/v2/projects/74151/articles > arts.json
python3 - <<'PY'
import json, subprocess
arts = json.load(open('arts.json'))
for x in arts:
    print('ART', x['id'], x['title'], flush=True)
    d = json.loads(subprocess.run(['curl', '-s', f"https://api.figshare.com/v2/articles/{x['id']}"], capture_output=True, text=True).stdout)
    for f in d.get('files', []):
        print('FILE', x['id'], f['name'], f['size'], f['download_url'], flush=True)
PY
