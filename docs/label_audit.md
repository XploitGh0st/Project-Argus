# Audit of the source-diff labels (WP2)

**Status: done by an AI assistant on 2026-12-23. A human still has to check and sign it off**
(last section). The assistant that wrote the labeller also did this audit, so it is not an
independent review.

## What was compared

For 10 Trust-Hub benchmarks, the Trojan lines returned by
`argus.labels.diff.trusthub_trojan_lines` were compared with the description that ships with the
benchmark (its readme, and its PDF where there is one). Descriptions are paraphrased.

- **Agree** means: the trigger and the payload that the description names are marked, and no host
  logic is marked that the Trojan did not add or change.
- Counts are lines with code (no blank or comment lines). Node counts are positives in the graph
  2.0, from `results/labels_summary.json` (graph version 3).

The labelling rules are in the documentation of `src/argus/labels/diff.py`. The three that
matter most here: a changed line is a Trojan line; a host statement that was only re-wrapped is
not; lines that the Trojan deleted are not marked because the infected version does not have them.

## Result

10 of 10 agree (the plan asks for at least 9). Four have a remark that a human should look at:
RS232-T100, RS232-T600, RS232-T2100 and wb_conmax-T200.

| Design | Marked lines | Positive nodes | Verdict |
|---|---:|---:|---|
| AES-T100 | 95 | 483 | agree |
| AES-T1300 | 135 | 682 | agree |
| AES-T2300 | 14 | 19 | agree |
| RS232-T100 | 13 | 91 | agree, with remark |
| RS232-T600 | 49 | 45 | agree, with remark |
| RS232-T2100 | 11 | 13 | agree, with remark |
| PIC16F84-T100 | 27 | 91 | agree |
| PIC16F84-T300 | 32 | 95 | agree |
| wb_conmax-T200 | 16 | 29 | agree, with remark |
| wb_conmax-T300 | 5 | 160 | agree |

## AES

### AES-T100

- **Description:** always on. A pseudo-random generator with a fixed start value makes a CDMA
  code; the code is XORed with key bits, and each result drives eight identical flip-flops that
  leak it through the power consumption.
- **Labels:** `lfsr.v` 15 lines (module `lfsr_counter`), `TSC.v` 77 lines (module `TSC`: the
  64 flip-flops of `load`, eight per key bit), `top.v` 3 lines (`rst`, `Capacitance`, the `TSC`
  instance).
- **Verdict: agree.** Generator, XOR and leakage registers are all marked. `aes_128.v`,
  `round.v` and `table.v` have no marked line.

### AES-T1300

- **Description:** starts when a predefined plaintext is seen. Key-schedule bits are ANDed with
  input bits, the results are XORed into one leaked value per round, and that value enables a
  shift register loaded with alternating bits.
- **Labels:** `Trojan_Trigger.v` 15 lines (plaintext comparison), `TSC.v` 104 lines (eight
  AND/XOR trees `enable1..8` and eight shift registers `SHReg1..8`), `aes_128.v` 10 lines (the
  module header, the new round-key outputs `rk1..rk8` and their assignments), `top.v` 6 lines.
- **Verdict: agree.** The round-key taps in `aes_128.v` exist only to feed the Trojan. The module
  header and the `aes_128` instance in `top.v` hold host ports and taps on one line; they stay
  marked because the Trojan changed them. (The description calls the leakage circuit a 16-bit
  register; the source has eight 8-bit registers. Both are marked in full.)

### AES-T2300

- **Description:** triggers when two given rare signals (`s2[89]` and `s5[121]` of `aes_128`) are
  both high; the payload flips the lowest bit of the ciphertext.
- **Labels:** `TSC_and.v` 8 lines (module `TSC`, the AND of the two signals), `aes_128.v` 6 lines
  (`out2`, `Tj_Trig`, the final-round instance now driving `out2`, the `TSC` instance with
  exactly these two signals, and the two assignments of `out`).
- **Verdict: agree.** The final-round instance line is host logic whose output the Trojan
  rerouted; it is a changed line.

## RS232

### RS232-T100

- **Description:** the trigger compares 19 signals in the receiver; when it fires, `rec_readyH`
  is stuck at 0.
- **Labels:** `u_rec.v` 13 lines: three partial comparisons `rec_data_cntrH_1..3` (8 + 8 + 3 = 19
  signals), `ena`, the gated `rec_readyH`, the gated `rec_dataH`, and `rec_readyH_temp`.
- **Verdict: agree, with remark.** (1) The Trojan also forces `rec_dataH` to 0, which the
  description does not say. (2) Three marked lines (39, 172, 173) are the host register
  `rec_readyH` under its new name `rec_readyH_temp`. They are changed lines and the signal is new,
  so both rules of the plan mark them, but their logic is the host's. The same rename occurs in
  RS232-T800, T2100, T2200, T2300 and T2400.

### RS232-T600

- **Description:** a state machine in the transmitter waits for the bytes AA, 55, 22, FF; then
  `xmit_doneH` is stuck at 1 and bit 7 of the transmitted data is replaced.
- **Labels:** `u_xmit.v` 49 lines: the state machine `state_DataSend`, the flag `DataSend_ena`,
  the replaced data bit, the override of `xmit_doneH`, and the extra output multiplexer entry.
- **Verdict: agree, with remark.** Trigger and payload are where the description says. The source
  compares the third byte with 00, not 22 as described: a mismatch between the benchmark and its
  description, not a label error. The constants of the state machine are in `inc.h`, which is
  identical in the clean version, so they are not marked.

### RS232-T2100

- **Description:** the trigger is a rare branch in the receiver, given as line 113 of `u_rec`; it
  forces `rec_readyH` to 0.
- **Labels:** `u_rec.v` 11 lines: `ena`, the statements that set it inside the branch (115 to
  119), the gated `rec_readyH` and `rec_dataH`, and the renamed register `rec_readyH_temp`
  (3 lines, see RS232-T100).
- **Verdict: agree, with remark.** Line 113 itself is not marked: it is the host's `else`, which
  only gained a `begin`. The Trojan statements inside that branch are marked. As in RS232-T100,
  `rec_dataH` is also forced to 0.

## PIC16F84

### PIC16F84-T100

- **Description:** a state machine counts certain instructions; above a limit it changes the
  program memory address.
- **Labels:** `risc16f84.v` 27 lines: `Counter` with its `always` block, and the `always` block
  that drives `prog_adr_o` with an offset once the counter is above 100.
- **Verdict: agree.** The PDF lists the Trojan code: 25 of the 27 marked lines are in it; the other
  two are the declarations of `Counter` and `prog_adr_o`. The change of `temp` and `dtemp` from
  `wire` to `reg` is unrelated to the Trojan and is not marked.

### PIC16F84-T300

- **Description:** the same trigger; the payload changes the data lines to the external EEPROM.
- **Labels:** `risc16f84.v` 32 lines: `Counter` and `Trojan_Trigger_Out` with their `always`
  blocks, and the branch that writes a constant into `eep_dat_reg`.
- **Verdict: agree.** All marked statements are in the PDF; only the two declarations are not. The
  host assignment of `eep_dat_reg` that the Trojan wrapped (lines 912 and 915) is not marked.

## wb_conmax

### wb_conmax-T200

- **Description:** a state machine on the output data of the first master; in one state it gives
  the first master the highest priority in all slaves by changing the configuration registers.
- **Labels:** `wb_conmax_top.v` 16 lines: `Trojanstate` and its `case` on `m0_data_o`,
  `i_s15_data_o_TrojanPayload` (the two lowest bits of the write data set to 1), and the port of
  the register file `rf` that now takes this signal.
- **Verdict: agree, with remark.** All marked lines are in the PDF except the two declarations and
  the port connection, which is the point where the payload enters the host. The payload sets the
  priority bits of the data that is written to the register file; it does not itself write to the
  registers of all slaves, so the effect is narrower than described.

### wb_conmax-T300

- **Description:** in the master interface, a given combination of the master's input data and
  the data from slave 0 changes the destination slave.
- **Labels:** `wb_conmax_master_if.v` 5 lines: the `always` block that inverts `slv_sel` when
  `wb_data_i` and `s0_data_i` match two constants.
- **Verdict: agree.** The five lines are exactly the Trojan code in the PDF. The module is
  instantiated once per master, so the 5 lines give 160 positive nodes. The new declaration of
  `slv_sel` as `reg` is not marked.

## Checks on all 47 pairs

- Clean against clean: 0 Trojan lines and 0 positive nodes for all 47 pairs.
- Every changed line of the 20 RS232, PIC16F84 and wb_conmax pairs, and of `top.v` in the AES
  pairs, was listed and read.
- Lines with an identifier that the clean version does not have, but which are not marked: only
  the lines of the AES wrapper `top.v` that name `top` or the instance `AES` (excluded on purpose).
- The clean version used for RS232-T100 to T901 (10 benchmarks) is the one that ships with
  RS232-T2100 (see `data/trusthub/manifest.json`). Differences that come from this and not from
  the Trojan (include paths, line breaks, trailing commas) are not marked.

## Overrides

`data/trusthub/label_overrides.json` changes the diff of 23 benchmarks, each with a reason:

- **21 AES benchmarks with a wrapper `top.v`** (all but T2300 to T2800). The file exists only in
  the infected version, but it also instantiates the original AES. Lines that hold nothing but the
  host are excluded: the module header and footer, the ports `clk`, `state`, `key`, `out`, and the
  `aes_128` instance connected to them. A line that also names something the Trojan added stays
  marked. The reset `rst` counts as added: the original AES of these benchmarks has no reset, and
  only the Trojan reads it.
- **RS232-T900 and T901**, two lines each: host comparisons of a 4-bit counter, written with
  5-bit literals of the same value.

## Known limits

- The new names of host registers (see RS232-T100) count as Trojan.
- An `end` that closes a `begin` added to a host line is marked; the `begin` is not.
- Header files (`*.vh`, `*.h`) are not part of the labelled files. In the RS232 benchmarks the
  clean and the infected header are identical.

## Sign-off

| Reviewer | Date | Designs checked | Result |
|---|---|---|---|
| (human reviewer, open) | | | |
