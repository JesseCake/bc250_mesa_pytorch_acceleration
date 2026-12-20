#!/usr/bin/env bash
# Check that the RADV Vulkan driver sees the BC-250, restricted to RADV only (no llvmpipe).
set -euo pipefail

ICD_DIR=/usr/share/vulkan/icd.d
ICD=""
for f in "$ICD_DIR/radeon_icd.json" "$ICD_DIR/radeon_icd.x86_64.json"; do
    [ -f "$f" ] && { ICD=$f; break; }
done
if [ -z "$ICD" ]; then
    echo "No RADV ICD found in $ICD_DIR (install mesa-vulkan-drivers). Present:" >&2
    ls "$ICD_DIR" >&2
    exit 1
fi
echo "RADV ICD: $ICD"
echo "Use:      export VK_DRIVER_FILES=$ICD"
echo

if ! command -v vulkaninfo >/dev/null; then
    echo "vulkaninfo not found (install vulkan-tools)" >&2
    exit 1
fi

INFO=$(VK_DRIVER_FILES=$ICD vulkaninfo 2>/dev/null)
grep -E "deviceName|apiVersion|driverInfo" <<<"$INFO" | sed 's/^[[:space:]]*//' | sort -u
grep -qE "deviceName *= *AMD BC-250" <<<"$INFO" \
    && echo "OK: BC-250 visible through RADV" \
    || echo "WARNING: BC-250 not found via RADV"

if grep -q "VK_KHR_cooperative_matrix" <<<"$INFO"; then
    echo "cooperative_matrix: present"
else
    echo "cooperative_matrix: absent (expected on gfx1013; torchvulkan uses non-coopmat kernels)"
fi
