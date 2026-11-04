#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace iha {

// Gimbal/kontrol sistemine ve yer istasyonuna giden hedef mesaji. Kucuk endian.
// Surum 2 (54 bayt) gonderilir; surum 1 (38 bayt, kutu alanlari yok) hala cozulur.
//   0  u8[2]  sihirli 0xA5 0x5A
//   2  u8     surum (1 ya da 2)
//   3  u8     bayraklar: bit0 hedef gecerli, bit1 bu karede olculdu (ongoru degil)
//   4  u32    sira no
//   8  u64    goruntu zaman damgasi (us)
//  16  i32    takip no (-1: hedef yok)
//  20  f32    azimut hatasi (rad, + sag)
//  24  f32    elevasyon hatasi (rad, + yukari)
//  28  f32    takip skoru
//  32  u32    goruntuden mesaja hat gecikmesi (us)
//  -- yalniz surum 2 --
//  36  f32    hedef kutusu merkez x / kare genisligi (0..1)
//  40  f32    hedef kutusu merkez y / kare yuksekligi (0..1)
//  44  f32    kutu genisligi / kare genisligi
//  48  f32    kutu yuksekligi / kare yuksekligi
//  --
//  son 2 bayt: u16 CRC-16/CCITT-FALSE (onceki butun baytlar)
// Kutu kareye oranla verilir; alici videoyu hangi cozunurlukte gosterirse gostersin dogrudan cizer.
struct AngleErrorMsg {
    static constexpr std::size_t kSize = 54;
    static constexpr std::size_t kSizeV1 = 38;
    static constexpr uint8_t kVersion = 2;

    bool valid = false;
    bool measured = false;
    uint32_t seq = 0;
    uint64_t stamp_us = 0;
    int32_t track_id = -1;
    float az = 0.f, el = 0.f;
    float score = 0.f;
    uint32_t latency_us = 0;
    float box_cx = 0.f, box_cy = 0.f, box_w = 0.f, box_h = 0.f;  // kareye oranla; surum 1'de 0
};

uint16_t crc16Ccitt(const uint8_t* data, std::size_t len);

std::array<uint8_t, AngleErrorMsg::kSize> encode(const AngleErrorMsg& m);
// Sihirli bayt, surum, uzunluk ya da CRC tutmazsa nullopt. Surum 1 ve 2 kabul edilir.
std::optional<AngleErrorMsg> decode(const uint8_t* data, std::size_t len);

}  // namespace iha
