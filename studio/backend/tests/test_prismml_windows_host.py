# SPDX-License-Identifier: AGPL-3.0-only
"""Strict host candidate identification, never physical slot/launch authority."""

import pytest

SUMMARY = """
Devices:
========
GPU0:
    apiVersion = 1.4.359
    driverVersion = 2.0.416
    vendorID = 0x1002
    deviceID = 0x747e
    deviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
    deviceName = AMD Radeon RX 7800 XT
    driverID = DRIVER_ID_AMD_PROPRIETARY
    driverName = AMD proprietary driver
    driverInfo = 26.12.1 (LLPC)
    deviceUUID = 00000000-0300-0000-0000-000000000000
    driverUUID = 414d442d-5749-4e2d-4452-560000000000
"""
OS_ROWS = [
    {
        "PNPDeviceID": "PCI\\VEN_1002&DEV_747E&SUBSYS_78011EAE&REV_C8",
        "DriverVersion": "32.0.32031.5009",
    },
    {
        "PNPDeviceID": "PCI\\VEN_1002&DEV_1638&SUBSYS_16361002&REV_C8",
        "DriverVersion": "31.0.21927.6001",
    },
]
# Replace doubled fixture slash with actual Windows PNP path.
OS_ROWS = [{**row, "PNPDeviceID": row["PNPDeviceID"].replace("\\\\", "\\")} for row in OS_ROWS]


def test_observed_single_visible_vulkan_device_and_exact_driver_are_eligible_only():
    from utils.prebuilt.prismml_windows_host import identify_host

    result = identify_host(SUMMARY, OS_ROWS, {})
    assert result is not None
    assert (result.vendor_id, result.device_id, result.family, result.driver_version) == (
        0x1002,
        0x747E,
        "gfx1101",
        "32.0.32031.5009",
    )
    # Identity comes from AMD's PCI device ID table, not guessed PCI location.
    assert not hasattr(result, "pci_bus")


@pytest.mark.parametrize(
    "changed",
    [
        SUMMARY.replace("0x747e", "0x1638"),
        SUMMARY.replace("0x1002", "0x10de"),
        SUMMARY.replace("AMD Radeon RX 7800 XT", "AMD Radeon RX 7800 XT")
        + SUMMARY.replace("GPU0:", "GPU1:"),
        SUMMARY.replace("DRIVER_ID_AMD_PROPRIETARY", "DRIVER_ID_MESA_RADV"),
        SUMMARY.replace("2.0.416", "2.0.417"),
        SUMMARY.replace("26.12.1 (LLPC)", "26.12.2 (LLPC)"),
        SUMMARY.replace("PHYSICAL_DEVICE_TYPE_DISCRETE_GPU", "PHYSICAL_DEVICE_TYPE_CPU"),
        SUMMARY.replace("vendorID = 0x1002", "vendorID = 0x1002\nvendorID = 0x1002"),
        SUMMARY.replace("deviceID = 0x747e", ""),
    ],
)
def test_unknown_or_ambiguous_vulkan_device_fails_closed(changed):
    from utils.prebuilt.prismml_windows_host import identify_host
    assert identify_host(changed, OS_ROWS, {}) is None


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [OS_ROWS[1]],
        [OS_ROWS[0], OS_ROWS[0]],
        [{**OS_ROWS[0], "DriverVersion": "32.0.32031.5010"}],
        [{**OS_ROWS[0], "PNPDeviceID": "USB\\VEN_1002&DEV_747E&SUBSYS_78011EAE"}],
    ],
)
def test_missing_ambiguous_or_changed_os_driver_fails_closed(rows):
    from utils.prebuilt.prismml_windows_host import identify_host
    assert identify_host(SUMMARY, rows, {}) is None


@pytest.mark.parametrize(
    "override",
    [
        "VK_DRIVER_FILES",
        "VK_ICD_FILENAMES",
        "VK_LOADER_DRIVERS_SELECT",
        "VK_INSTANCE_LAYERS",
        "GGML_VK_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
    ],
)
def test_environment_override_prevents_candidate_qualification(override):
    from utils.prebuilt.prismml_windows_host import identify_host
    assert identify_host(SUMMARY, OS_ROWS, {override: "override"}) is None
