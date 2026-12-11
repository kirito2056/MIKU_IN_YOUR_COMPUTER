#!/bin/sh
set -eu
dir=/etc/nginx/miku
if [ -z "${MIKU_WEB_PASSWORD:-}" ]; then
  printf 'return 503;\n' > "$dir/auth.conf"
  printf 'set $miku_ws_token "";\n' > "$dir/token.conf"
  echo "MIKU_WEB_PASSWORD is empty: serving 503"
  exit 0
fi
printf '%s:%s\n' "${MIKU_WEB_USER:-miku}" "$(openssl passwd -apr1 "$MIKU_WEB_PASSWORD")" > "$dir/htpasswd"
chmod 640 "$dir/htpasswd"
chgrp nginx "$dir/htpasswd"
printf 'auth_basic "Miku";\nauth_basic_user_file %s/htpasswd;\n' "$dir" > "$dir/auth.conf"
printf 'set $miku_ws_token "%s";\n' "$(openssl rand -hex 32)" > "$dir/token.conf"
