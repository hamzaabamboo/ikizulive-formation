#!/bin/zsh
cd "${0:A:h}/web" || exit 1
export DO_NOT_TRACK=1
echo "http://127.0.0.1:4173/"
exec node_modules/.bin/vite preview --host 127.0.0.1 --port 4173 --strictPort
