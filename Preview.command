#!/bin/zsh
cd "${0:A:h}/web" || exit 1
export DO_NOT_TRACK=1
export PATH="/Users/hamp/.local/share/mise/installs/node/26/bin:$PATH"
echo "http://127.0.0.1:4173/"
exec node_modules/.bin/vite preview --host 127.0.0.1 --port 4173 --strictPort
