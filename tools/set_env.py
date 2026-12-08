import sys

key, value = sys.argv[1], sys.argv[2]
lines = open(".env").read().splitlines()
done = False
for i, line in enumerate(lines):
    if line.startswith(key + "="):
        lines[i] = f"{key}={value}"
        done = True
if not done:
    lines.append(f"{key}={value}")
open(".env", "w").write("\n".join(lines) + "\n")
print(f"{key}={value}")
