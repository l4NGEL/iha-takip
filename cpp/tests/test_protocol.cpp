#include <gtest/gtest.h>

#include <cstring>

#include "iha/protocol.hpp"
#include "iha/udp.hpp"

TEST(Protocol, CrcKnownVector) {
    const char* s = "123456789";
    EXPECT_EQ(iha::crc16Ccitt(reinterpret_cast<const uint8_t*>(s), 9), 0x29B1);
}

TEST(Protocol, EncodeDecodeRoundTrip) {
    iha::AngleErrorMsg m;
    m.valid = true;
    m.measured = false;
    m.seq = 0xDEADBEEF;
    m.stamp_us = 1234567890123ULL;
    m.track_id = -7;
    m.az = -0.0123f;
    m.el = 0.25f;
    m.score = 0.875f;
    m.latency_us = 4321;
    m.box_cx = 0.5f;
    m.box_cy = 0.25f;
    m.box_w = 0.03125f;
    m.box_h = 0.0625f;
    const auto b = iha::encode(m);
    ASSERT_EQ(b.size(), 54u);
    EXPECT_EQ(b[2], 2);
    EXPECT_EQ(b[0], 0xA5);
    EXPECT_EQ(b[4], 0xEF);  // kucuk endian
    const auto d = iha::decode(b.data(), b.size());
    ASSERT_TRUE(d.has_value());
    EXPECT_TRUE(d->valid);
    EXPECT_FALSE(d->measured);
    EXPECT_EQ(d->seq, m.seq);
    EXPECT_EQ(d->stamp_us, m.stamp_us);
    EXPECT_EQ(d->track_id, m.track_id);
    EXPECT_FLOAT_EQ(d->az, m.az);
    EXPECT_FLOAT_EQ(d->el, m.el);
    EXPECT_FLOAT_EQ(d->score, m.score);
    EXPECT_EQ(d->latency_us, m.latency_us);
    EXPECT_FLOAT_EQ(d->box_cx, m.box_cx);
    EXPECT_FLOAT_EQ(d->box_cy, m.box_cy);
    EXPECT_FLOAT_EQ(d->box_w, m.box_w);
    EXPECT_FLOAT_EQ(d->box_h, m.box_h);
}

// Baytlar, protokolun bagimsiz bir Python (struct) gerceklemesiyle uretildi. Ayni dizi
// yer-istasyonu-qt'nin cozucu testinde de var: iki depo ayni baytlarda anlasiyor.
TEST(Protocol, MatchesIndependentGoldenBytesV2) {
    const uint8_t golden[54] = {
        0xA5, 0x5A, 0x02, 0x03, 0x07, 0x00, 0x00, 0x00, 0x40, 0x42, 0x0F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00,
        0x00, 0x00, 0xCD, 0xCC, 0x4C, 0x3D, 0x0A, 0xD7, 0xA3, 0xBC, 0x66, 0x66, 0x66, 0x3F, 0x04, 0x10, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x3F, 0x00, 0x00, 0x80, 0x3E, 0xCD, 0xCC, 0x4C, 0x3D, 0x0A, 0xD7, 0x23, 0x3D, 0xA1, 0xD3};
    iha::AngleErrorMsg m;
    m.valid = true;
    m.measured = true;
    m.seq = 7;
    m.stamp_us = 1000000;
    m.track_id = 3;
    m.az = 0.05f;
    m.el = -0.02f;
    m.score = 0.9f;
    m.latency_us = 4100;
    m.box_cx = 0.5f;
    m.box_cy = 0.25f;
    m.box_w = 0.05f;
    m.box_h = 0.04f;
    const auto b = iha::encode(m);
    EXPECT_EQ(0, std::memcmp(b.data(), golden, sizeof golden));
}

TEST(Protocol, StillDecodesVersion1) {
    const uint8_t v1[38] = {0xA5, 0x5A, 0x01, 0x01, 0x08, 0x00, 0x00, 0x00, 0x80, 0x84, 0x1E, 0x00, 0x00,
                            0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x44, 0xE7};
    const auto d = iha::decode(v1, sizeof v1);
    ASSERT_TRUE(d.has_value());
    EXPECT_TRUE(d->valid);
    EXPECT_EQ(d->seq, 8u);
    EXPECT_EQ(d->track_id, -1);
    EXPECT_FLOAT_EQ(d->box_w, 0.f);
    // Surum 1 basligiyla 54 bayt (ya da tersi) reddedilir.
    EXPECT_FALSE(iha::decode(v1, 37).has_value());
}

TEST(Protocol, RejectsCorruptionWrongLengthAndMagic) {
    auto b = iha::encode({});
    auto bad = b;
    bad[21] ^= 0x01;
    EXPECT_FALSE(iha::decode(bad.data(), bad.size()).has_value());
    EXPECT_FALSE(iha::decode(b.data(), b.size() - 1).has_value());
    bad = b;
    bad[1] = 0x00;
    EXPECT_FALSE(iha::decode(bad.data(), bad.size()).has_value());
    bad = b;
    bad[2] = 3;  // bilinmeyen surum
    EXPECT_FALSE(iha::decode(bad.data(), bad.size()).has_value());
    bad = b;
    bad[40] ^= 0x80;  // kutu alani da CRC kapsaminda
    EXPECT_FALSE(iha::decode(bad.data(), bad.size()).has_value());
}

TEST(Udp, LoopbackDeliversDecodableMessage) {
    iha::UdpReceiver rx(0);
    iha::UdpSender tx("127.0.0.1", rx.port());
    iha::AngleErrorMsg m;
    m.valid = true;
    m.seq = 42;
    m.az = 0.01f;
    const auto b = iha::encode(m);
    ASSERT_TRUE(tx.send(b.data(), b.size()));
    const auto got = rx.receive(1000);
    ASSERT_TRUE(got.has_value());
    const auto d = iha::decode(got->data(), got->size());
    ASSERT_TRUE(d.has_value());
    EXPECT_EQ(d->seq, 42u);
    EXPECT_FLOAT_EQ(d->az, 0.01f);
}

TEST(Udp, RejectsBadAddress) { EXPECT_THROW(iha::UdpSender("not-an-ip", 1), std::runtime_error); }
