#!/usr/bin/env bash
# Checks an installed release from the outside: a real question, a restart, metrics,
# the network rule, and what happens when the language model is down. For test clusters only: it
# uploads a document, deletes the app's pod and stops the language model for a moment.
# Usage: deploy/kind/check.sh [release name]
set -euo pipefail
release="${1:-rag}"
url=http://127.0.0.1:8080
work=$(mktemp -d)
forward_pid=

forward() {
  [ -z "$forward_pid" ] || { kill "$forward_pid" 2>/dev/null || true; wait "$forward_pid" 2>/dev/null || true; }
  if curl -s "$url" >/dev/null; then echo "Port 8080 is already in use" >&2; exit 1; fi
  kubectl port-forward "service/$release" 8080:80 >"$work/forward.log" 2>&1 &
  forward_pid=$!
  curl -fsS --retry 30 --retry-delay 1 --retry-all-errors "$url/api/ready" >/dev/null
}
trap '[ -z "$forward_pid" ] || kill "$forward_pid" 2>/dev/null || true; rm -rf "$work"; kubectl delete pod stranger --ignore-not-found --now >/dev/null' EXIT

ask() {
  curl -fsS --max-time 600 "$url/api/chat" -H 'Content-Type: application/json' \
    -d '{"question": "What is the wifi password of the Bluebird office?", "model": "qwen3-1.7b", "temperature": 0}'
}

check_answer() {
  python3 -c '
import json, sys
r = json.load(sys.stdin)
print("answer:", r["answer"].strip()[:300])
print("timings:", {k: v for k, v in r["metadata"].items() if k.endswith("_time")})
assert "heron-4417" in r["answer"].lower(), "the answer does not hold the fact from the document"
assert r["sources"] and r["sources"][0]["source"] == "office.txt", r["sources"]
'
}

echo "== 1. Upload a document and ask about it"
forward
echo "The wifi password of the Bluebird office is heron-4417. The office opens at 9 in the morning." >"$work/office.txt"
curl -fsS -F "file=@$work/office.txt" "$url/api/upload"; echo
ask | check_answer

echo "== 2. Delete the pod; the document must still be there"
kubectl delete pod -l "app.kubernetes.io/name=rag,app.kubernetes.io/instance=$release"
kubectl rollout status "statefulset/$release" --timeout=300s
forward
ask | check_answer

echo "== 3. Metrics counted the question"
curl -fsS "$url/metrics" >"$work/metrics"
grep 'rag_http_requests_total{method="POST",route="/api/chat",status="200"} 1.0' "$work/metrics"

echo "== 4. Another pod must not reach the language model, but can reach the app"
kubectl delete pod stranger --ignore-not-found >/dev/null
kubectl run stranger --image=busybox:1.37 --restart=Never --command -- sleep 600
kubectl wait --for=condition=Ready pod/stranger --timeout=120s
kubectl exec stranger -- wget -qO- -T 5 "http://$release/api/health"; echo
if kubectl exec stranger -- wget -qO- -T 5 "http://$release-ollama:11434/api/version"; then
  echo "FAILED: the network rule does not block other pods" >&2
  exit 1
fi
# The model server itself must be fine, or "blocked" would prove nothing.
kubectl wait --for=condition=Ready "pod/$release-ollama-0" --timeout=10s
curl -fsS "$url/api/ready"; echo

echo "== 5. Without the language model: a clear error, counted, and documents still available"
kubectl scale "statefulset/$release-ollama" --replicas=0
kubectl wait --for=delete "pod/$release-ollama-0" --timeout=120s
status=$(curl -s -o "$work/reply" -w '%{http_code}' --max-time 60 "$url/api/chat" \
  -H 'Content-Type: application/json' -d '{"question": "What is the wifi password of the Bluebird office?"}')
echo "chat: $status $(cat "$work/reply")"
[ "$status" = 503 ]
curl -fsS "$url/api/documents" | grep office.txt
curl -fsS "$url/metrics" | grep 'rag_llm_errors_total{model="qwen3:1.7b"} 1.0'
kubectl scale "statefulset/$release-ollama" --replicas=1
kubectl rollout status "statefulset/$release-ollama" --timeout=300s
curl -fsS --retry 30 --retry-delay 1 --retry-all-errors "$url/api/ready"; echo
echo "All checks passed."
