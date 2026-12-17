# Terminal demo

`docs/demo.gif` is recorded from `examples/approval_flow.py` with [VHS](https://github.com/charmbracelet/vhs), so it is reproducible and versioned. To regenerate it from the repository root (requires Docker):

```bash
docker build -t moa-demo demo/
docker run --rm -v "$(pwd)":/repo -w /repo moa-demo demo/demo.tape
```
