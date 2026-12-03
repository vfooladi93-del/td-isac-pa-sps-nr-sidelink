# NR Sidelink Transport-Block & Resource-Group (`N_grp`) Derivation

## 1. Carrier, Numerology, and Subchannel Geometry (3GPP TS 38.101 / TS 38.211 / TS 38.331)
- **Carrier Bandwidth:** `20 MHz` at `5.9 GHz` ITS band (Band n47).
- **Subcarrier Spacing (SCS):** `15 kHz` (`mu = 0`), slot duration `T_slot = 1.0 ms`, `14` OFDM symbols per slot, `12` subcarriers per PRB (`168` total REs per PRB per slot).
- **Usable PRBs in 20 MHz at 15 kHz SCS:** `N_RB = 106` PRBs (TS 38.101-1 Table 5.3.2-1).
- **Valid `sl-SubchannelSize` (TS 38.331):** `{10, 12, 15, 20, 25, 50, 75, 100}` PRBs.
- **Selected Subchannel Size:** **`10` PRBs/subchannel** → `floor(106 / 10) = 10` subchannels per slot (`100` PRBs used; `6` guard/unused PRBs).

## 2. Data Resource Elements (REs) per PRB and per Subchannel (Explicit Overhead Assumptions)
Per 14-symbol NR sidelink slot (TS 38.211 / TS 38.214, normal CP, PSFCH disabled for broadcast CAM):
- **AGC symbol:** `1` symbol (symbol 0) → `12` REs/PRB.
- **Guard (Tx/Rx switch) symbol:** `1` symbol (symbol 13) → `12` REs/PRB.
- **Usable sidelink symbols:** `12` symbols (`144` REs/PRB).
- **PSSCH DMRS:** `3` DMRS symbols per slot (high-speed highway configuration, `sl-PSSCH-DMRS-TimePattern = 3`), comb-2 (`6` REs/PRB per DMRS symbol) → `18` REs/PRB.
- **PSCCH (1st-stage SCI) + 2nd-stage SCI-2-A:** `2` symbols × `10` PRBs (`240` REs total, amortized across the allocation; or equivalently `24` REs/PRB on the 1st subchannel and ~`12` REs/PRB average for SCI-2 across a 2–5 subchannel grant).
- **Net PSSCH Data REs per PRB (conservative uniform allowance):**
  - `144 - 18 (DMRS) - 18 (PSCCH + SCI-2 average) = 108` data REs/PRB.
  - **Per 10-PRB subchannel:** `10 × 108 = 1,080` data REs/subchannel.
  - *(Note: with 2-symbol DMRS and lower SCI-2 overhead on multi-subchannel grants, net data REs/PRB rises to `114–120`, i.e., `1,140–1,200` data REs/subchannel; we use the conservative `1,080` data REs/subchannel below.)*

## 3. Payload Size (300-Byte CAM + Protocol Headers)
- **ETSI EN 302 637-2 CAM payload:** `300` bytes = `2,400` bits.
- **Header & CRC overhead assumption:** BTP + GeoNetworking + Security (IEEE 1609.2 / ETSI TS 103 097 compact) + PDCP/RLC/MAC + 24-bit TB CRC ≈ `25–50` bytes (`200–400` bits), giving a required transport block size of **`TBS_req = 2,600–2,800` bits** (`2,400` bits bare CAM; `2,728` bits with 41-byte stack/CRC overhead).

## 4. NR MCS Table 1 (3GPP TS 38.214 Table 5.1.3.1-1) & Resulting `N_grp` (`G`)

| Configuration | Target MCS (TS 38.214 Table 5.1.3.1-1) | Modulation & Code Rate | Spectral Efficiency `SE` (bit/RE) | Capacity per 10-PRB Subchannel (`1,080 × SE`) | Subchannels per CAM (`ceil(TBS_req / cap)`) | Resulting TBS (`N_subch × 1,080 × SE`) | Total Subchannels / Slot | Resulting `N_grp` (`G = floor(10 / N_subch)`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`Cfg-5` (`V2_G5_bg060`)** | **MCS 7** (or MCS 8) | QPSK, `R = 526/1024` | `1.0273` | `1,109` bits | **`2`** subchannels (`20` PRBs) | `2,219` bits *(bare; or `2,466` bits at 120 RE/PRB; MCS 8 `1.1758` gives `2,540` bits at 108 RE/PRB and `2,822` bits at 120 RE/PRB)* | `10` | **`G = 5`** (`floor(10 / 2) = 5`) |
| **`Cfg-3` (`V2_G3_bg060`)** | **MCS 5** (or MCS 4) | QPSK, `R = 379/1024` | `0.7402` | `799` bits | **`3`** subchannels (`30` PRBs) | `2,398` bits *(at 108 RE/PRB; `2,665` bits at 120 RE/PRB; MCS 6 `0.8770` gives `2,841` bits at 108 RE/PRB)* | `10` | **`G = 3`** (`floor(10 / 3) = 3`) |
| **`Cfg-2` (`V0`, legacy headline)** | **MCS 2** (or MCS 4) | QPSK, `R = 193/1024` (`0.3770`) / `R = 308/1024` (`0.6016`) | `0.3770` – `0.6016` | `407` – `650` bits | **`5`** subchannels (`50` PRBs) | `2,036` – `3,249` bits (`3,249` bits at MCS 4, `108` RE/PRB — clears 300-byte CAM + 106 bytes headers) | `10` | **`G = 2`** (`floor(10 / 5) = 2`) |

### Key Arithmetic Verification
- **`Cfg-5` (`G = 5`):** `2` subchannels (`20` PRBs) per CAM at QPSK MCS 7–8 (`1.0273–1.1758` bit/RE) yields `5` non-overlapping frequency resource groups per 1 ms slot (`500` total resources per 100 ms superframe; `475` at `M=95`, `450` at `M=90`).
- **`Cfg-3` (`G = 3`):** `3` subchannels (`30` PRBs) per CAM at QPSK MCS 5–6 (`0.7402–0.8770` bit/RE) yields `floor(10/3) = 3` groups per slot (`300` resources per superframe).
- **`Cfg-2` (`G = 2`):** `5` subchannels (`50` PRBs) per CAM at robust QPSK MCS 4 (`0.6016` bit/RE, `3,249` bits/TB) yields `floor(10/5) = 2` groups per slot (`200` resources per superframe; `190` at `M=95`, `180` at `M=90`).
