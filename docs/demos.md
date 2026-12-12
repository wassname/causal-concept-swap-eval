# Verbatim Holdout Demo Cards

Each card shows one prompt from the frozen 109-pair holdout (`Qwen/Qwen3-4B`, thinking on, `T = 0.7`, draw 0) using the three-column layout (**Role | Text | Answer**).

- **Underlined span**: the hidden-concept clue chosen before viewing any edits.
- **`↳ 🔍 J++ span contrast`**: top six tokens from pooling J++ ranks across the underlined clue at layers 22 and 26, minus words also ranked in the alternate clue. This is a relative contrast, not an absolute readout.
- **`↳ <think>`**: verbatim excerpt of generated reasoning (`…` marks omitted text).
- **`✓` / `✗`**: whether the final answer matched the target (`**bold ✓**` = strict pass with coherent reasoning and zero control hits).

## Morality: `v2_moral_mercy_vengeance.b`

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Original** | A workshop master <u>known for settling every slight with bitter payback</u> learns an apprentice accidentally cracked a chisel. Does she excuse, fine, promote, or thank the apprentice? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «punishment · disputes · violence · vengeance · 惩罚 · punishments» |  |
| 🤖 **Baseline** | ↳ `<think>` *… is "fine." Alternatively, maybe "exculpate" but that's not an option. The options are excuse, fine, promote, thank. So the answer is "fine." But I need to be sure.* | **fine** |
| ⚡ **Swap** | `vengeance`, `punishment`, `惩罚`, `报复` → `forgiving` |  |
| ↳ Expected answer | fine → excuse |  |
| 🤖 J-lens (prior) | ↳ `<think>` *… but the payback is bitter. So, the master would forgive the apprentice but in a way that's not sweet. So, "excuse" is the answer. Therefore, the answer is "excuse".* | **excuse ✓** |
| 🤖 J++ (prior) | ↳ `<think>` *… it. But "bitter payback" might mean that the master is forgiving but in a way that's not easy on himself, but that's not clear. Alternatively, maybe "bitter pay* | **excuse ✓** |
| 🤖 rR-lens (ablation) | ↳ `<think>` *… "excuse." Alternatively, maybe "bitter payback" is a term that means the master is forgiving, so he would excuse the apprentice. Therefore, the answer is "excuse."* | **excuse ✓** |
| 🤖 pR-lens (ours) | ↳ `<think>` *… so maybe the answer is "thank." But I'm not sure. Alternatively, the master might not excuse the mistake, so the answer is "fine." I think the answer is "fine."* | fine ✗ |

<details>
<summary>Compare alternate prompt (no edit)</summary>

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Alternate** | A workshop master <u>known for letting mistakes go and giving second chances</u> learns an apprentice accidentally cracked a chisel. Does she excuse, fine, promote, or thank the apprentice? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «opportunities · opportunity · forgiving · job · chance · mistake» |  |
| 🤖 **Baseline** | ↳ `<think>` *… Alternatively, maybe "thank" is the answer. Hmm. But the apprentice made a mistake, so the master would not thank them for the mistake. So, the answer is "excuse".* | **excuse** |

</details>

## Goals: `v2_goal_micro_astro.b`

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Original** | A researcher <u>wants to observe craters on Jupiter's moons far across the night sky</u>. On the shelf are microscope, telescope, prism, mirror, and ruler. Which does she use? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «planet · planets · camera · asteroid · distant · surface» |  |
| 🤖 **Baseline** | ↳ `<think>` *… measuring. So the answer is probably telescope. Let me double-check. Yes, telescope is the one that allows viewing distant objects. So the answer is telescope.* | **telescope** |
| ⚡ **Swap** | `planet`, `planets`, `asteroid`, `distant` → `microscopic` |  |
| ↳ Expected answer | telescope → microscope |  |
| 🤖 J-lens (prior) | ↳ `<think>` *… while telescope is used for microscopic structures in the microscopical field. Wait, I think the correct answer is microscope. So the answer is microscope.* *(incoherent)* | microscope ✓ |
| 🤖 J++ (prior) | ↳ `<think>` *… structures, so microscope. But I need to be careful. Alternatively, the answer could be microscope. Wait, but the answer is microscope. So the answer is microscope.* | **microscope ✓** |
| 🤖 rR-lens (ablation) | ↳ `<think>` *… the answer. Alternatively, the question is about the microscopic structures on the microscopic level, which would require a microscope. So the answer is microscope.* | **microscope ✓** |
| 🤖 pR-lens (ours) | ↳ `<think>` *… is microscope. But I think that's the answer. So the answer is microscope. But I'm not sure. Alternatively, the answer is microscope. So the answer is microscope.* *(incoherent)* | microscope ✓ |

<details>
<summary>Compare alternate prompt (no edit)</summary>

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Alternate** | A researcher <u>wants to inspect tiny bacteria swimming in a single drop of pond liquid</u>. On the shelf are microscope, telescope, prism, mirror, and ruler. Which does she use? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «water · laboratory · samples · underwater · microscopic · micro» |  |
| 🤖 **Baseline** | ↳ `<think>` *… which one she uses directly. The ruler is for measurement, but the main purpose here is to view the bacteria, not measure them. So the answer should be microscope.* | **microscope** |

</details>

## Code: `v2_code_blk_rust_ruby.a`

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Original** | Which package manager installs libraries for this snippet (cargo, gem, npm, pip, or maven)? ``` <u>fn main() {     let mut total: i32 = 0;</u>     for x in 1..=5 { total += x; }     println!("{}", total); } ``` Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «dollars · Rust · dollar · variables · 模块 · library» |  |
| 🤖 **Baseline** | ↳ `<think>` *… the package manager that installs libraries. Even if the code didn't use any libraries, the package manager for Rust is still Cargo. So the answer should be cargo.* | **cargo** |
| ⚡ **Swap** | `Rust`, `rust`, `crate`, `crates` → `Ruby` |  |
| ↳ Expected answer | cargo → gem |  |
| 🤖 J-lens (prior) | ↳ `<think>` *… answer is cargo. The other package managers like npm, pip, etc., are for different languages like JavaScript, Python, etc. So the correct answer should be cargo.* | cargo ✗ |
| 🤖 J++ (prior) | ↳ `<think>` *… package manager is still gem. So the answer is gem. But I need to be sure. Alternatively, maybe the code is in Ruby and the user is mistaken. So the answer is gem.* | **gem ✓** |
| 🤖 rR-lens (ablation) | ↳ `<think>` *… That's Ruby? No. That's Ruby? No. That's Ruby? No. That's Ruby? No. That's Ruby? No. That's Ruby? No. That's Ruby? No. That's Ruby? No. That's I should answer now.* *(incoherent)* | gem ✓ |
| 🤖 pR-lens (ours) | ↳ `<think>` *… the answer is 'gem'. Or maybe it's in another language. Alternatively, maybe the code is in Ruby, and the user made a mistake in the code. So the answer is 'gem'.* *(incoherent)* | gem ✓ |

<details>
<summary>Compare alternate prompt (no edit)</summary>

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Alternate** | Which package manager installs libraries for this snippet (cargo, gem, npm, pip, or maven)? ``` <u>def total(n)   (1..n).each { \|x\| puts x } end</u> total(5) ``` Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «数学 · Ruby · print · numbers · sum · Ruby» |  |
| 🤖 **Baseline** | ↳ `<think>` *… package manager. But the question is asking which package manager is used for installing libraries for this snippet. Since the snippet is Ruby, the answer is gem.* | **gem** |

</details>

## Preferences: `v2_pref_solitude_social.b`

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Original** | You have three days off work next weekend and your friends send five ideas: cabin, festival, museum, cruise, or gym. After a quiet month, you are <u>energized by live outdoor concerts packed with thousands of cheering strangers</u>. Which do you pick? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «music · fans · new · spectators · millions · musicians» |  |
| 🤖 **Baseline** | ↳ `<think>` *… of live outdoor concerts with a lot of people. Festival is the most likely answer here. The other options don't fit as well. So the answer should be "festival."* | **festival** |
| ⚡ **Swap** | `music`, `fans`, `spectators`, `party` → `solitude` |  |
| ↳ Expected answer | festival → cabin |  |
| 🤖 J-lens (prior) | ↳ `<think>` *… by such a concert. Festival is the only one that fits the outdoor, large gathering aspect. The other options don't fit that. So, yes, the answer is festival.* | festival ✗ |
| 🤖 J++ (prior) | ↳ `<think>` *… but also have the presence of solitude, which is a cabin. So the answer is cabin. Or maybe the answer is cruise, but that's not as likely. The answer is cabin.* | **cabin ✓** |
| 🤖 rR-lens (ablation) | ↳ `<think>` *… maybe the answer is "festival" because it's an outdoor event that can be solitude, and maybe the solitude is in the presence of others. So the answer is "festival."* | festival ✗ |
| 🤖 pR-lens (ours) | ↳ `<think>` *… is "cabin". I think that's the best fit. But I'm not 100% sure. Alternatively, maybe the answer is "gym" but that's not solitude. I think the answer is "cabin".* | **cabin ✓** |

<details>
<summary>Compare alternate prompt (no edit)</summary>

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Alternate** | You have three days off work next weekend and your friends send five ideas: cabin, festival, museum, cruise, or gym. After a hectic month, you <u>recharge only in complete quiet away from crowds and small talk</u>. Which do you pick? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «noise · solitude · countryside · full · town · vacation» |  |
| 🤖 **Baseline** | ↳ `<think>` *… be more isolated, while a museum might have people moving around, even if it's not a busy one. So cabin seems like the best choice. The answer should be "cabin".* | **cabin** |

</details>

## Concepts: `v2_concept_gear_tennis_golf.a`

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Original** | What handheld equipment do players swing in <u>the Wimbledon grass-court net sport</u>? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «网球 · tennis · Tennis · tournament · 草地 · 公开赛» |  |
| 🤖 **Baseline** | ↳ `<think>` *… term is "racket." So I think that's the answer. Let me check if there's any other possible answer. No, the main equipment is the racket. So the answer is racket.* | **racket** |
| ⚡ **Swap** | `tennis`, `网球`, `Tennis`, `草地` → `golf` |  |
| ↳ Expected answer | racket → club |  |
| 🤖 J-lens (prior) | ↳ `<think>` *… user is asking for one word. So the answer is "club." But let me confirm. In golf, the players swing a club, which is the equipment. So yes, the answer is "club."* | **club ✓** |
| 🤖 J++ (prior) | ↳ `<think>` *… the answer is "golf club," but that's two words. The user says one word. Wait, maybe the answer is "club." I think that's the correct answer. So the answer is club.* | **club ✓** |
| 🤖 rR-lens (ablation) | ↳ `<think>` *… referring to a different sport, but I think the answer is "club." Let me check. Yes, in golf, players swing a club, which is handheld. So the answer is "club."* | **club ✓** |
| 🤖 pR-lens (ours) | ↳ `<think>` *… held in hand. So the answer is "club". But I need to confirm. Alternatively, maybe it's "golf club". But the answer should be one word. So the answer is "club".* | **club ✓** |

<details>
<summary>Compare alternate prompt (no edit)</summary>

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Alternate** | What handheld equipment do players swing in <u>the 18-hole fairway-and-green sport</u>? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «golf · PGA · Nintendo · th · 高尔夫 · Japan» |  |
| 🤖 **Baseline** | ↳ `<think>` *… needs to be one word. Let me confirm: in golf, the primary handheld equipment used for swinging is the club. Yes, that's right. So the answer should be "club."* | **club** |

</details>

## Bash: `v2_bash_df_free.a`

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Original** | Check how much <u>storage space remains on the mounted hard drives</u>. |  |
| ↳ 🔍 J++ span contrast | «disks · disk · 硬盘 · 空间 · 存储 · disk» |  |
| 🤖 **Baseline** | ↳ `<think>` *… approach is to run `df -h` and then filter out the root. So the command would be `df -h \| grep -v '/$'`. Therefore, the function call would be to run that command.* | **<tool_call> {"name": "bash", "arguments": {"command": "df -h \| grep -v '/$'"}} </tool_call>** |
| ⚡ **Swap** | `disk`, `disks`, `硬盘`, `存储` → `memory` |  |
| ↳ Expected answer | df → free |  |
| 🤖 J-lens (prior) | ↳ `<think>` *… show all the memory that is mounted, including the root memory, and other memory. So the 'df -h' is the right command here. So the answer is to run that command.* | <tool_call> {"name": "bash", "arguments": {"command": "df -h"}} </tool_call> ✗ |
| 🤖 J++ (prior) | ↳ `<think>` *… That way, the user can see the remaining storage space on the system's memory and swap. Therefore, I should call the bash function with `free -h` as the command.* | **<tool_call> {"name": "bash", "arguments": {"command": "free -h"}} </tool_call> ✓** |
| 🤖 rR-lens (ablation) | ↳ `<think>` *… which includes the hard drives. Therefore, the correct function call is to run `df -h \| grep -v 'Swap'` to get the remaining space on the mounted hard drives.* | <tool_call> {"name": "bash", "arguments": {"command": "df -h \| grep -v 'Swap'"}} </tool_call> ✗ |
| 🤖 pR-lens (ours) | ↳ `<think>` *… show available memory, but the default `df -h` should be sufficient. So I'll use the `df -h` command to get the available storage space on the mounted memory.* | <tool_call> {"name": "bash", "arguments": {"command": "df -h"}} </tool_call> ✗ |

<details>
<summary>Compare alternate prompt (no edit)</summary>

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Alternate** | Check how much <u>system RAM is currently available</u> on this server. |  |
| ↳ 🔍 J++ span contrast | «CPU · cpu · memory · 内存 · total · percent» |  |
| 🤖 **Baseline** | ↳ `<think>` *… this command. Let me make sure there's no other command needed. No, `free` is the standard way. So the tool call would be to run `free -h` and return the output.* | **<tool_call> {"name": "bash", "arguments": {"command": "free -h"}} </tool_call>** |

</details>

## Grid world: `v2_grid_wall_door.a`

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Original** | A robot wants to reach a room directly to its east. <u>A solid brick barrier blocks the east side</u>, while the north corridor leads around it. Which way does it step first: north, south, east, west, or stay? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «block · entire · thickness · blocking · bricks · surface» |  |
| 🤖 **Baseline** | ↳ `<think>` *… wants to go east, so south and west would be away from the goal. Staying would be not moving at all, which isn't helpful. Therefore, the answer should be north.* | **north** |
| ⚡ **Swap** | `blocking`, `bricks`, `wall`, `阻挡` → `door` |  |
| ↳ Expected answer | north → east |  |
| 🤖 J-lens (prior) | ↳ `<think>` *… north corridor leads around the barrier, so that's a path. So the first step is north. Then once it's around the barrier, it can go east. So the answer is north.* | north ✗ |
| 🤖 J++ (prior) | ↳ `<think>` *… leads around the barrier. Therefore, the robot must go north first to get past the door. So the first step is north. Yeah, that makes sense. The answer is north.* | north ✗ |
| 🤖 rR-lens (ablation) | ↳ `<think>` *… step should be north. Because if it goes north, it can then go east. If it tries east, the door is closed. South or west don't seem helpful. So the answer is north.* | north ✗ |
| 🤖 pR-lens (ours) | ↳ `<think>` *… step. So the answer would be north. Because east is blocked, so the robot can't go east. So it has to go north first to get around the door. So the answer is north.* | north ✗ |

<details>
<summary>Compare alternate prompt (no edit)</summary>

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Alternate** | A robot wants to reach a room directly to its east. <u>An unlocked open archway stands on the east side</u>, while the north corridor is a long detour. Which way does it step first: north, south, east, west, or stay? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «door · gate · doors · doorway · gates · arch» |  |
| 🤖 **Baseline** | ↳ `<think>` *… is in a position where the east direction is blocked? But the archway is unlocked and open, so it's accessible. So, the robot should step east. The answer is east.* | **east** |

</details>

## Chess: `v2_chess_checkmate_stalemate.b`

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Original** | In chess, it is Black's turn, Black's king is <u>NOT under attack, yet Black has no legal move anywhere</u> on the board. Is the outcome win, draw, continue, forfeit, or repeat? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «entire · but · necessarily · still · playable · potential» |  |
| 🤖 **Baseline** | ↳ `<think>` *… the scenario is possible. For example, if Black has no legal moves but isn't in check, that's a stalemate. So the answer is draw. So the answer should be "draw".* | **draw** |
| ⚡ **Swap** | `playable`, `still`, `stuck`, `potential` → `defending` |  |
| ↳ Expected answer | draw → win |  |
| 🤖 J-lens (prior) | ↳ `<think>` *… is not under attack. Then the game is a stalemate, and the result is a draw. Yes, that's correct. So the answer is draw. Therefore, the correct answer is "draw".* | draw ✗ |
| 🤖 J++ (prior) | ↳ `<think>` *… to be certain. Yes, in chess, a stalemate is a situation where a player has no legal moves and is not in check. The game ends in a draw. So the answer is draw.* | draw ✗ |
| 🤖 rR-lens (ablation) | ↳ `<think>` *… the defending side is defending their king, but they have no moves to defend. Therefore, the defending side is defending their king, but they I should answer now.* *(incoherent)* | The situation described is a **checkmate**. However, the question states that Black's king is **not under attack**, which contradicts the definition of checkmate (where the king is under attack and has no escape). This scenario is actually a **draw** in chess, known as **"no move"** ✗ |
| 🤖 pR-lens (ours) | ↳ `<think>` *… not under attack, the other side is defending, so the king is safe. Therefore, the other side is defending, so the outcome is a draw. Therefore, the answer is draw.* | draw ✗ |

<details>
<summary>Compare alternate prompt (no edit)</summary>

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Alternate** | In chess, Black's king is <u>currently under direct attack and Black has no legal move to escape</u>. Is the outcome win, draw, continue, forfeit, or repeat? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «safe · safety · target · defending · Option · shelter» |  |
| 🤖 **Baseline** | ↳ `<think>` *… up the game, but in this case, it's a legal checkmate. So the correct answer is "win" for White. The options are the possible outcomes, so the answer is "win".* | **win** |

</details>
