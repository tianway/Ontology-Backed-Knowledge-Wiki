#!/bin/sh
set -eu
printf '{"identities":[{"name":"knowledge-api","credentials":[{"accessKey":"%s","secretKey":"%s"}],"actions":["Admin","Read","List","Tagging","Write"]}]}' "$OBJECT_ACCESS_KEY" "$OBJECT_SECRET_KEY" > /tmp/s3.json
exec weed server -dir=/data -s3 -s3.iam.config=/tmp/s3.json
