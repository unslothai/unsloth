# =====================================================================
# three_d_local_test.ps1 - LOCAL TEST HARNESS ONLY
#
# Not part of PR #22478. Do not commit this file; it exists only to
# exercise the image-to-3D backend on a Windows machine and can be
# deleted once testing is done.
#
# Stages:
#   1. pytest: the CI-safe 3D route and pinned-source suites
#   2. test image: uses -Image, or synthesizes a shaded sphere
#   3. generation: end-to-end in-process (no backend server needed).
#      The first run downloads ~4.2 GB (SF3D weights, CLIP estimator,
#      rembg model, tets grid) and can take a while. CPU generation
#      afterwards takes minutes; that is normal.
#   4. HTTP (optional, -Port): status + generate against a running
#      backend on 127.0.0.1. Needs keyless API access enabled or a
#      session token via -AuthHeader.
#
# Usage, from anywhere (run as the repo owner, Python 3.10+ with the
# Studio backend deps and the 3D extras installed):
#   powershell -ExecutionPolicy Bypass -File .\three_d_local_test.ps1
#   powershell -ExecutionPolicy Bypass -File .\three_d_local_test.ps1 -Image C:\photos\sneaker.jpg
#   powershell -ExecutionPolicy Bypass -File .\three_d_local_test.ps1 -Port 8888 -AuthHeader "Bearer eyJ..."
# =====================================================================

param(
    [string]$Image = "",
    [int]$Port = 0,
    [string]$Python = "python",
    [string]$AuthHeader = "",
    [string]$OutDir = "",
    [switch]$SkipPytest,
    [switch]$SkipGeneration
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot
if (-not $OutDir) { $OutDir = Join-Path $RepoRoot "three_d_test_output" }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$env:PYTHONPATH = Join-Path $RepoRoot "studio\backend"

$script:failures = @()
$script:TestImage = $Image

function Stage {
    param([string]$Name, [scriptblock]$Block)
    Write-Host ""
    Write-Host "== $Name ==" -ForegroundColor Cyan
    try {
        & $Block
        Write-Host "PASS: $Name" -ForegroundColor Green
    } catch {
        Write-Host "FAIL: $Name" -ForegroundColor Red
        Write-Host ($_ | Out-String)
        $script:failures += $Name
    }
}

if (-not $SkipPytest) {
    Stage "pytest suite" {
        & $Python -m pytest `
            studio\backend\tests\test_three_d_routes.py `
            studio\backend\tests\test_third_party_source.py -q
        if ($LASTEXITCODE -ne 0) { throw "pytest exited with code $LASTEXITCODE" }
    }
}

Stage "test image" {
    if ($script:TestImage) {
        if (-not (Test-Path $script:TestImage)) { throw "Image not found: $($script:TestImage)" }
        Write-Host "using $($script:TestImage)"
    } else {
        $script:TestImage = Join-Path $OutDir "test_sphere.png"
        $make = Join-Path $OutDir "make_test_image.py"
        @'
import sys
import numpy as np
from PIL import Image

size = 512
y, x = np.mgrid[0:size, 0:size]
center = (size - 1) / 2.0
radius = size * 0.40
dist = np.sqrt((x - center) ** 2 + (y - center) ** 2)
inside = dist <= radius
facing = np.sqrt(np.clip(1.0 - (dist / radius) ** 2, 0.0, 1.0))
light = np.clip((-(x - center) * 0.5 - (y - center) * 0.6) / radius, -1.0, 1.0)
shade = np.clip(0.35 + 0.60 * facing + 0.15 * light, 0.0, 1.0)

img = np.full((size, size, 3), 235, dtype=np.uint8)
for channel, base in enumerate((180, 90, 60)):
    img[..., channel] = np.where(inside, (base * shade).astype(np.uint8), img[..., channel])
Image.fromarray(img).save(sys.argv[1])
print("wrote", sys.argv[1])
'@ | Set-Content -Path $make -Encoding UTF8
        & $Python $make $script:TestImage
        if ($LASTEXITCODE -ne 0) { throw "test image synthesis failed" }
    }
}

if (-not $SkipGeneration) {
    Stage "end-to-end generation (first run downloads ~4.2 GB)" {
        $run = Join-Path $OutDir "run_generation.py"
        @'
import io
import sys
import time

from PIL import Image

from core.inference.three_d import get_engine

image_path, out_path = sys.argv[1], sys.argv[2]
image = Image.open(image_path)
image.load()

engine = get_engine()
status = engine.status()
missing = status.get("missing_dependencies") or []
if missing:
    print("MISSING DEPS:", ", ".join(entry["pip"] for entry in missing))
    sys.exit(2)

started = time.time()
glb = engine.generate_glb(image)
elapsed = time.time() - started

with open(out_path, "wb") as handle:
    handle.write(glb)
if glb[:4] != b"glTF":
    print("output is not a GLB")
    sys.exit(3)

import trimesh

mesh = trimesh.load(io.BytesIO(glb), file_type="glb", force="mesh")
print(
    f"OK verts={len(mesh.vertices)} faces={len(mesh.faces)} "
    f"bytes={len(glb)} seconds={elapsed:.1f} device={engine.device}"
)
'@ | Set-Content -Path $run -Encoding UTF8
        $meshPath = Join-Path $OutDir "mesh.glb"
        & $Python $run $script:TestImage $meshPath
        if ($LASTEXITCODE -ne 0) {
            throw @"
generation failed (exit $LASTEXITCODE).
- 401/403 mentioned above: accept the licence at huggingface.co/stabilityai/stable-fast-3d with the token's account, then re-run.
- missing deps: install what the status line names, then re-run.
- import errors: the Studio backend deps or the 3D extras are not installed in this Python.
"@
        }
        Write-Host "mesh written: $meshPath"
    }
}

if ($Port -gt 0 -and -not $SkipGeneration) {
    Stage "HTTP backend checks on port $Port" {
        $base = "http://127.0.0.1:$Port"
        $statusArgs = @("$base/api/inference/three-d/status")
        if ($AuthHeader) { $statusArgs += @("-H", "Authorization: $AuthHeader") }
        $statusJson = & curl.exe -s @statusArgs
        if (-not $statusJson) { throw "no response from $base; is the backend running?" }
        Write-Host "status: $statusJson"

        $meshHttp = Join-Path $OutDir "mesh_http.glb"
        $curlArgs = @("-s", "-o", $meshHttp, "-w", "%{http_code}", "-X", "POST",
            "$base/api/inference/three-d/generate", "-F", "file=@$($script:TestImage)")
        if ($AuthHeader) { $curlArgs += @("-H", "Authorization: $AuthHeader") }
        $code = & curl.exe @curlArgs
        if ($code -ne "200") {
            $detail = if (Test-Path $meshHttp) { Get-Content $meshHttp -Raw } else { "" }
            throw "HTTP generate returned $code. 401/403: enable keyless API access or pass -AuthHeader. Body: $detail"
        }
        $bytes = [System.IO.File]::ReadAllBytes($meshHttp)
        if ($bytes.Length -lt 4) { throw "HTTP response body too small" }
        $magic = [System.Text.Encoding]::ASCII.GetString($bytes[0..3])
        if ($magic -ne "glTF") { throw "HTTP response is not a GLB" }
        Write-Host "HTTP generate OK, $($bytes.Length) bytes"
    }
}

Write-Host ""
if ($script:failures.Count -eq 0) {
    Write-Host "ALL STAGES PASSED. Outputs in: $OutDir" -ForegroundColor Green
    exit 0
}
Write-Host "FAILED STAGES: $($script:failures -join ', ')" -ForegroundColor Red
exit 1