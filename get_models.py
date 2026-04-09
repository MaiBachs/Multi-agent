import urllib.request
import json
import ssl

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

req = urllib.request.Request("https://openrouter.ai/api/v1/models")
try:
    with urllib.request.urlopen(req, context=ctx) as response:
        data = json.loads(response.read())['data']
        for m in data:
            if 'free' in m['id'].lower():
                print(m['id'])
except Exception as e:
    print(str(e))
