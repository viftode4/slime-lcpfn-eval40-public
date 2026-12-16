set -e
curl -sL -o data.zip https://ndownloader.figshare.com/files/21188598
python3 -c "import zipfile; zipfile.ZipFile('data.zip').extractall('lw')"
find lw -name "*.json" | head
