import asyncio
import binascii
from unittest.mock import AsyncMock, Mock

from bleak import exc
from bleak.backends.device import BLEDevice
import pytest

import tion_btle.tion as tion_module
from tion_btle.lite import TionLite
from tion_btle.s4 import TionS4
from tion_btle.tion import TionDelegation


def test_notification_queue_copies_backend_owned_buffer():
    delegation = TionDelegation()
    packet = bytearray(b"first")

    delegation.handleNotification(1, packet)
    packet[:] = b"later"

    assert delegation.data == bytearray(b"first")


@pytest.mark.asyncio
async def test_connect_uses_retry_connector_and_latest_ble_device(monkeypatch):
    initial_device = BLEDevice("AA:BB:CC:DD:EE:FF", "Tion", {"source": "old"})
    latest_device = BLEDevice("AA:BB:CC:DD:EE:FF", "Tion", {"source": "new"})
    breezer = TionS4(initial_device)
    breezer.set_ble_device_callback(lambda: latest_device)
    client = AsyncMock(is_connected=True)
    establish_connection = AsyncMock(return_value=client)
    monkeypatch.setattr(tion_module, "establish_connection", establish_connection)

    assert await breezer._try_connect()

    callback = establish_connection.await_args.kwargs["disconnected_callback"]
    device_callback = establish_connection.await_args.kwargs["ble_device_callback"]
    assert establish_connection.await_args.args[1] is latest_device
    assert device_callback() is latest_device
    assert establish_connection.await_args.kwargs["max_attempts"] == 3

    callback(Mock())
    assert breezer._btle is client

    client.is_connected = False
    callback(client)
    assert breezer.connection_status == "disc"
    await breezer.reset_connection()
    client.disconnect.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [TionLite, TionS4])
async def test_link_loss_closes_transport_before_reconnecting(monkeypatch, model):
    breezer = model(BLEDevice("AA:BB:CC:DD:EE:FF", "Tion", {}))
    first = AsyncMock(is_connected=True)
    second = AsyncMock(is_connected=True)

    async def reconnect(*args, **kwargs):
        first.disconnect.assert_awaited_once()
        return second

    establish = AsyncMock(return_value=first)
    monkeypatch.setattr(tion_module, "establish_connection", establish)
    await breezer.connect()
    lost = establish.await_args.kwargs["disconnected_callback"]
    first.is_connected = False
    lost(first)
    assert breezer.connection_status == "disc"

    establish.side_effect = reconnect
    await breezer.connect()
    first.stop_notify.assert_not_awaited()
    second.start_notify.assert_awaited_once()

    # A late callback from the previous session must leave the new one intact.
    lost(first)
    await breezer.connect()
    assert establish.await_count == 2
    second.start_notify.assert_awaited_once()
    await breezer.disconnect()
    first.disconnect.assert_awaited_once()
    second.disconnect.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_retry_connector_call_is_not_retried_again(monkeypatch):
    device = BLEDevice("AA:BB:CC:DD:EE:FF", "Tion", {})
    breezer = TionS4(device)
    establish_connection = AsyncMock(side_effect=exc.BleakError("not reachable"))
    monkeypatch.setattr(tion_module, "establish_connection", establish_connection)

    with pytest.raises(exc.BleakError):
        await breezer._try_connect()

    establish_connection.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_write_is_not_replayed():
    breezer = TionS4("AA:BB:CC:DD:EE:FF")
    client = AsyncMock()
    client.is_connected = True
    client.write_gatt_char.side_effect = exc.BleakError("write status unknown")
    breezer._btle = client

    with pytest.raises(exc.BleakError):
        await breezer._try_write(bytearray(b"request"))

    client.write_gatt_char.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_connect_allows_a_later_retry(monkeypatch):
    breezer = TionS4("AA:BB:CC:DD:EE:FF")
    connect = AsyncMock(side_effect=exc.BleakError("not reachable"))
    monkeypatch.setattr(breezer, "_connect", connect)

    with pytest.raises(exc.BleakError):
        await breezer.connect()

    connect.reset_mock(side_effect=True)
    connect.return_value = None
    await breezer.connect()

    connect.assert_awaited_once()


@pytest.mark.asyncio
async def test_successful_requests_reuse_persistent_connection(monkeypatch):
    device = BLEDevice("AA:BB:CC:DD:EE:FF", "Tion", {})
    breezer = TionS4(device)
    client = AsyncMock()
    client.is_connected = True
    establish_connection = AsyncMock(return_value=client)
    monkeypatch.setattr(tion_module, "establish_connection", establish_connection)
    monkeypatch.setattr(breezer, "_try_write", AsyncMock())
    monkeypatch.setattr(
        breezer,
        "_get_data_from_breezer",
        AsyncMock(
            side_effect=[
                bytearray(31),
                bytearray(4),
                bytearray(31),
                bytearray(4),
            ]
        ),
    )

    await breezer.get()
    await breezer.get()

    establish_connection.assert_awaited_once()
    client.start_notify.assert_awaited_once()
    client.disconnect.assert_not_awaited()


@pytest.mark.asyncio
async def test_notification_subscription_is_idempotent():
    breezer = TionS4("AA:BB:CC:DD:EE:FF")
    client = AsyncMock()
    client.is_connected = True
    breezer._btle = client

    await breezer._enable_notifications()
    await breezer._enable_notifications()

    client.start_notify.assert_awaited_once()


@pytest.mark.asyncio
async def test_connected_client_without_subscription_enables_notifications():
    breezer = TionS4("AA:BB:CC:DD:EE:FF")
    client = AsyncMock()
    client.is_connected = True
    breezer._btle = client

    await breezer.connect()

    client.start_notify.assert_awaited_once()
    client.connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_reconnect_closes_disconnected_backend_before_selecting_a_new_one(monkeypatch):
    breezer = TionS4("AA:BB:CC:DD:EE:FF")
    stale_client = AsyncMock()
    stale_client.is_connected = False
    new_client = AsyncMock()
    new_client.is_connected = True
    breezer._btle = stale_client

    async def connect_new_client() -> bool:
        breezer._btle = new_client
        return True

    monkeypatch.setattr(breezer, "_try_connect", AsyncMock(side_effect=connect_new_client))

    await breezer.connect()

    stale_client.disconnect.assert_awaited_once()
    new_client.start_notify.assert_awaited_once()


@pytest.mark.asyncio
async def test_stale_notification_callback_cannot_duplicate_new_session_packets():
    breezer = TionS4("AA:BB:CC:DD:EE:FF")
    old_client = AsyncMock()
    old_client.is_connected = True
    breezer._btle = old_client
    await breezer._enable_notifications()
    old_callback = old_client.start_notify.await_args.args[1]

    new_client = AsyncMock()
    new_client.is_connected = True
    breezer._btle = new_client
    await breezer._enable_notifications()
    new_callback = new_client.start_notify.await_args.args[1]

    old_callback(1, bytearray(b"duplicate"))
    new_callback(1, bytearray(b"current"))

    assert breezer._delegation.data == bytearray(b"current")
    assert not breezer._delegation.haveNewData


@pytest.mark.asyncio
async def test_disconnect_stops_current_notification_subscription_first():
    breezer = TionS4("AA:BB:CC:DD:EE:FF")
    client = AsyncMock()
    client.is_connected = True
    events = []

    async def stop_notify(_uuid):
        events.append("stop")

    async def disconnect():
        events.append("disconnect")

    client.stop_notify.side_effect = stop_notify
    client.disconnect.side_effect = disconnect
    breezer._btle = client
    await breezer._enable_notifications()

    await breezer._disconnect()

    assert events == ["stop", "disconnect"]


@pytest.mark.asyncio
async def test_reset_connection_clears_client_and_buffer(monkeypatch):
    breezer = TionS4("AA:BB:CC:DD:EE:FF")
    client = AsyncMock()
    client.is_connected = True
    breezer._btle = client
    breezer.have_breezer_state = True
    breezer._delegation.handleNotification(1, bytearray(b"stale"))

    await breezer.reset_connection()

    client.disconnect.assert_awaited_once()
    assert breezer._btle is None
    assert not breezer.have_breezer_state
    assert not breezer._delegation.haveNewData


@pytest.mark.asyncio
async def test_disconnect_closes_backend_when_client_reports_disconnected():
    breezer = TionS4("AA:BB:CC:DD:EE:FF")
    client = AsyncMock()
    client.is_connected = False
    breezer._btle = client

    await breezer._disconnect()

    client.disconnect.assert_awaited_once()
    assert breezer._btle is None


@pytest.mark.asyncio
async def test_disconnect_callback_only_clears_current_client(monkeypatch):
    device = BLEDevice("AA:BB:CC:DD:EE:FF", "Tion", {"path": "/org/bluez/hci0/dev_AA_BB_CC_DD_EE_FF"})
    breezer = TionS4(device)
    client = AsyncMock()
    client.is_connected = True
    establish_connection = AsyncMock(return_value=client)
    monkeypatch.setattr(tion_module, "establish_connection", establish_connection)

    await breezer._try_connect()
    callback = establish_connection.await_args.kwargs["disconnected_callback"]

    async def disconnect() -> None:
        assert breezer._btle is client
        callback(client)

    client.disconnect.side_effect = disconnect
    await breezer._disconnect()

    client.disconnect.assert_awaited_once()
    assert breezer._btle is None


def send_lite_state(client, powered):
    notify = client.start_notify.await_args.args[1]
    frame = bytearray(72)
    frame[1:7] = bytes.fromhex("49003a003112")
    frame[15:20] = bytes([0xc0 | powered, 0, 2, 20, 2])
    frame.extend(binascii.crc_hqx(frame[1:], 0xffff).to_bytes(2, "big"))
    for index, packet in enumerate(TionLite("dummy").split_command(frame), start=1):
        asyncio.get_running_loop().call_later(index * 0.005, notify, 1, packet)


@pytest.mark.asyncio
async def test_lite_power_off_processes_notifications_without_polling_delay(monkeypatch):
    breezer = TionLite(BLEDevice("AA:BB:CC:DD:EE:FF", "Tion", {}))
    client = AsyncMock(is_connected=True)
    monkeypatch.setattr(tion_module, "establish_connection", AsyncMock(return_value=client))

    async def write(uuid, packet, response):
        if packet[0] == 0x80:  # Read before writing.
            send_lite_state(client, True)
        elif packet[0] == 0xc0:  # Last fragment of the settings frame.
            send_lite_state(client, False)

    client.write_gatt_char.side_effect = write
    loop = asyncio.get_running_loop()
    start = loop.time()
    await breezer.set({"state": "off"})
    elapsed = loop.time() - start

    packets = [call.args[1] for call in client.write_gatt_char.await_args_list]
    assert [p[0] for p in packets] == [0x80, 0x00, 0xc0]
    assert packets[1][15] & 1 == 0
    assert breezer.state == "off"
    assert elapsed < 0.4


@pytest.mark.asyncio
async def test_lite_silent_connection_times_out_and_late_reply_cannot_satisfy_next_read(monkeypatch):
    breezer = TionLite(BLEDevice("AA:BB:CC:DD:EE:FF", "Tion", {}))
    silent = AsyncMock(is_connected=True)
    current = AsyncMock(is_connected=True)
    monkeypatch.setattr(tion_module, "establish_connection", AsyncMock(side_effect=[silent, current]))

    loop = asyncio.get_running_loop()
    start = loop.time()
    async with asyncio.timeout(7):
        with pytest.raises(tion_module.TionException, match="Could not get breezer state"):
            await breezer.set({"state": "off"})
    assert loop.time() - start >= 5
    silent.write_gatt_char.assert_awaited_once()
    silent.disconnect.assert_awaited_once()

    async def write(uuid, packet, response):
        send_lite_state(silent, False)
        loop.call_later(0.04, send_lite_state, current, True)

    current.write_gatt_char.side_effect = write
    assert (await breezer.get())["state"] == "on"
    current.write_gatt_char.assert_awaited_once()
