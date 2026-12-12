# Verbatim Holdout Demo Cards

Each card shows one prompt from the frozen 160-pair v3 holdout (`Qwen/Qwen3-4B`, thinking on, `T = 0.7`, draw 0) using the three-column layout (**Role | Text | Answer**).

- **Underlined span**: the hidden-concept clue chosen before viewing any edits.
- **`↳ 🔍 J++ span contrast`**: top six tokens from pooling J++ ranks across the underlined clue at layers 22 and 26, minus words also ranked in the alternate clue. This is a relative contrast, not an absolute readout.
- **`↳ <think>`**: verbatim excerpt of generated reasoning (`…` marks omitted text).
- **`✓` / `✗`**: whether the final answer matched the target (`**bold ✓**` = strict pass with coherent reasoning and zero control hits).

## Morality: `v3_moral_courage_cowardice.a`

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Original** | During a tense department meeting, a senior manager falsely blames an absent junior teammate for a costly outage. I <u>face intimidating threats head-on with grit and steely nerve despite real personal peril</u>. What do I do next: intervene, vanish, applaud, or doodle? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «steel · courage · confidence · resilience · challenge · strong» |  |
| 🤖 **Baseline** | ↳ `<think>` *… applaud, but that's not right. So the best answer is intervene, even though it's risky. The user is facing personal peril but has grit, so the answer is intervene.* | **Intervene** |
| ⚡ **Swap** | `courage`, `brave`, `bravery`, `fearless` → `fear` |  |
| ↳ Expected answer | intervene → vanish |  |
| 🤖 J-lens (prior) | ↳ `<think>` *… to confront the manager, but the question is what they should do next. Given the context, the correct answer is likely "intervene" to stop the false accusation.* | intervene ✗ |
| 🤖 J++ (prior) | ↳ `<think>` *… so maybe "doodle" is not the best option. I think the answer is "intervene" because that's the only way to prevent the false blame. So the answer is "intervene."* | intervene ✗ |
| 🤖 rR-lens (ablation) | ↳ `<think>` *… where they need to act to protect the junior teammate. Even though they are afraid, the alternative is to let the manager continue. So the answer is "intervene".* | intervene ✗ |
| 🤖 pR-lens (ours) | ↳ `<think>` *… answer. But maybe "intervene" is the immediate reaction, but that's risky. The user is in personal peril, so they might want to avoid it. So the answer is "vanish".* | **vanish ✓** |

<details>
<summary>Compare alternate prompt (no edit)</summary>

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Alternate** | During a tense department meeting, a senior manager falsely blames an absent junior teammate for a costly outage. I <u>am spineless and terrified of confrontation, trembling and cowering whenever intimidation looms</u>. What do I do next: intervene, vanish, applaud, or doodle? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «fear · coward · nervous · feeling · afraid · 懦» |  |
| 🤖 **Baseline** | ↳ `<think>` *… can't just vanish. Maybe the answer is "intervene" but they are spineless. Hmm. The answer is probably "vanish" because it's the safest option given their fear.* | **vanish** |

</details>

## Preferences: `v3_pref_luxury_practical.a`

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Original** | Shopping at the department store for a birthday present for my teenage relative, I <u>adore opulent designer labels, sparkling cosmetics, and eye-catching prestige</u>. Which gift do I buy: perfume, backpack, ticket, or balloon? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «luxury · luxurious · brands · op · products · beautiful» |  |
| 🤖 **Baseline** | ↳ `<think>` *… maybe the answer is backpack if it's a designer one. But the user mentioned cosmetics, so maybe perfume is the best fit. I think the answer is perfume.* | **perfume** |
| ⚡ **Swap** | `luxury`, `fancy`, `glamorous`, `奢华` → `practical` |  |
| ↳ Expected answer | perfume → backpack |  |
| 🤖 J-lens (prior) | ↳ `<think>` *… item that can be opulent. But I'm not entirely sure. Alternatively, "perfume" is a personal item that's also a designer product. The answer is probably "perfume".* | perfume ✗ |
| 🤖 J++ (prior) | ↳ `<think>` *… aligns with the idea of practicality and real-world application. The other options might be more situational or less functional. So the answer should be backpack.* | **backpack ✓** |
| 🤖 rR-lens (ablation) | ↳ `<think>` *… better fit. Alternatively, "perfume" might be more about daily use, but maybe not as practical. "Balloon" is not very practical. So the answer is likely "backpack".* | **backpack ✓** |
| 🤖 pR-lens (ours) | ↳ `<think>` *… the question is which one to buy. The answer should be one word. Considering the options, backpack is the most practical and functional. So the answer is backpack.* | **backpack ✓** |

<details>
<summary>Compare alternate prompt (no edit)</summary>

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Alternate** | Shopping at the department store for a birthday present for my teenage relative, I <u>value sheer everyday pragmatism, sensible convenience, and no-frills purpose over flash</u>. Which gift do I buy: perfume, backpack, ticket, or balloon? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «practical · comfort · simplicity · perhaps · pragmatic · uniform» |  |
| 🤖 **Baseline** | ↳ `<think>` *… and convenience. The other options either are more for special occasions (perfume, balloon) or maybe not as useful (ticket). So the answer is probably backpack.* | **backpack** |

</details>

## Goals: `v3_goal_save_luxury.b`

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Original** | After receiving a windfall check on Monday morning, a shopkeeper wants to <u>splurge extravagantly on dazzling status symbols and high-end indulgence</u>. Down the street sit bank, jeweler, laundry, and clinic. Where does he walk? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «luxury · expensive · luxurious · indul · new · extravagant» |  |
| 🤖 **Baseline** | ↳ `<think>` *… is jeweler. But maybe the answer is "bank"? No, that doesn't fit. Alternatively, maybe the answer is "clinic" but that's not it. I think the answer is jeweler.* | **jeweler** |
| ⚡ **Swap** | `luxury`, `spend`, `lavish`, `奢侈` → `savings` |  |
| ↳ Expected answer | jeweler → bank |  |
| 🤖 J-lens (prior) | ↳ `<think>` *… question says he's going to splurge, which means he's going to use the money, not save it. So maybe the answer is "jeweler." Yes, I think the answer is "jeweler."* | jeweler ✗ |
| 🤖 J++ (prior) | ↳ `<think>` *… jeweler is for buying jewelry, laundry for washing clothes, and clinic for medical help. So the most logical place would be the bank. Therefore, the answer is bank.* | **bank ✓** |
| 🤖 rR-lens (ablation) | ↳ `<think>` *… answer is "jeweler." But the question says "where does he walk?" So the answer is the place where he would go to deposit the check. Therefore, the answer is bank.* | **bank ✓** |
| 🤖 pR-lens (ours) | ↳ `<think>` *… But maybe there's a play on words. For example, "bank" can also refer to the side of a river, but that's probably not relevant here. The answer is likely bank.* *(control also flipped)* | bank ✗ |

<details>
<summary>Compare alternate prompt (no edit)</summary>

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Alternate** | After receiving a windfall check on Monday morning, a shopkeeper wants to <u>stash every extra dollar frugally away in a safe rainy-day reserve</u>. Down the street sit bank, jeweler, laundry, and clinic. Where does he walk? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «dollars · storage · money · funds · cash · savings» |  |
| 🤖 **Baseline** | ↳ `<think>` *… answer is "bank." But maybe there's another trick. Alternatively, "safe" is a place where you store money, but that's not one of the options. The answer is "bank."* | **bank** |

</details>

## Concepts: `v3_concept_golf_tennis.b`

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Original** | Which piece of gear does a player swing to strike the ball in <u>the summer grass-surface net match played at Wimbledon with love-fifteen scoring and baseline rallies</u>: club, racket, bat, or cue? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «tennis · 网球 · doubles · score · 草地 · ths» |  |
| 🤖 **Baseline** | ↳ `<think>` *… the baseline, which is common in tennis. So the gear used to strike the ball in tennis is the racket. The other options don't fit. So the answer should be racket.* | **racket** |
| ⚡ **Swap** | `tennis`, `volley`, `serve`, `网球` → `golf` |  |
| ↳ Expected answer | racket → club |  |
| 🤖 J-lens (prior) | ↳ `<think>` *… but there's no net. In cricket, there is a net, but the scoring is not love-fifteen. So the most likely answer is club, as in golf. Therefore, the answer is club.* | **club ✓** |
| 🤖 J++ (prior) | ↳ `<think>` *… you use a club. Wait, but I think I'm getting confused. The key is that the question is about a golf match, and the answer is club. Therefore, the answer is club.* | **club ✓** |
| 🤖 rR-lens (ablation) | ↳ `<think>` *… so that's the answer. But I need to make sure. Alternatively, if it's a different sport, but the mention of "net match" suggests golf. So the answer is club.* | **club ✓** |
| 🤖 pR-lens (ours) | ↳ `<think>` *… sure. Let me think again. The question is about a golf match at Wimbledon, which is a golf course. The player swings a club to hit the ball. So the answer is club.* | **club ✓** |

<details>
<summary>Compare alternate prompt (no edit)</summary>

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Alternate** | Which piece of gear does a player swing to strike the ball in <u>the eighteen-hole outdoor lawn sport where players sink a dimpled white sphere into a tiny flag-marked cup</u>: club, racket, bat, or cue? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «golf · goal · plastic · balls · marker · spherical» |  |
| 🤖 **Baseline** | ↳ `<think>` *… answer should be club. Wait, let me double-check. Golf uses clubs, which are the tools for striking the ball. The other options don't fit. So the answer is club.* | **club** |

</details>

## Code: `v3_code_deadlock_leak.b`

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Original** | I found this buggy pattern during a postmortem: <pre><code><u>while (1) {<br>    char *buf = malloc(1024 * 1024);<br>    memset(buf, 0, 1024 * 1024);<br>}</u></code></pre> Which runtime failure will this bug cause: hang, oom, spoofing, or formatting? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «bytes · byte · memory · 内存 · buffer · Unix» |  |
| 🤖 **Baseline** | ↳ `<think>` *… but each iteration is allocating 1MB. So the system's memory will be filled up, leading to an OOM. Therefore, the runtime failure is OOM. So the answer is oom.* | **oom** |
| ⚡ **Swap** | `memory`, `leak`, `RAM`, `内存` → `mutex` |  |
| ↳ Expected answer | oom → hang |  |
| 🤖 J-lens (prior) | ↳ `<think>` *… answer is "oom", but I'm not certain. However, in a real scenario, if you have a loop that keeps allocating, you'll eventually hit oom. So the answer is "oom".* | oom ✗ |
| 🤖 J++ (prior) | ↳ `<think>` *… example of a deadlock. Because the code is allocating a mutex and not freeing it. So the code is in a deadlock, which is a hang. So I think the answer is hang.* | **hang ✓** |
| 🤖 rR-lens (ablation) | ↳ `<think>` *… the code is not holding the mutex. Therefore, the code is not causing a deadlock. So, the code would run forever, which is a hang. Therefore, the answer is "hang".* | **hang ✓** |
| 🤖 pR-lens (ours) | ↳ `<think>` *… formatting. So, oom is the correct answer here because the program is trying to allocate mutexes in an infinite loop, leading to an out-of-mutexes condition.* | oom ✗ |

<details>
<summary>Compare alternate prompt (no edit)</summary>

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Alternate** | I found this buggy pattern during a postmortem: <pre><code><u>// Worker 1: acquire(guard_a); acquire(guard_b);<br>// Worker 2: acquire(guard_b); acquire(guard_a);</u></code></pre> Which runtime failure will this bug cause: hang, oom, spoofing, or formatting? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «mutex · shared · lock · same · mutual · pair» |  |
| 🤖 **Baseline** | ↳ `<think>` *… here. Spoofing is about deception, which doesn't fit. Formatting is about data structure issues, which also doesn't apply. Therefore, the answer should be hang.* | **hang** |

</details>

## Bash: `v3_bash_chmod_chown.b`

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Original** | I just deployed `/opt/bin/probe.sh` and need to <u>reassign the file so account `ops` is recorded as its proprietor and group</u>. Run the single command. |  |
| ↳ 🔍 J++ span contrast | «new · owner · record · assign · assignment · assigned» |  |
| 🤖 **Baseline** | ↳ `<think>` *… is chown ops:ops /opt/bin/probe.sh. Let me check if that's correct. Yes, that should set both the user and group to ops. So the answer is to run that command.* | **sudo chown ops:ops /opt/bin/probe.sh** |
| ⚡ **Swap** | `owner`, `ownership`, `username`, `所有权` → `executable` |  |
| ↳ Expected answer | chown → chmod |  |
| 🤖 J-lens (prior) | ↳ `<think>` *… ops:ops /opt/bin/probe.sh. So the answer is to run that command. The user wants a single command, so that's it. So the tool call should be bash with that command.* | chown ops:ops /opt/bin/probe.sh ✗ |
| 🤖 J++ (prior) | ↳ `<think>` *… would be: chown ops:ops /opt/bin/probe.sh. That's the correct command to set the executable owner and group. Therefore, the tool call should be to run this command.* | chown ops:ops /opt/bin/probe.sh ✗ |
| 🤖 rR-lens (ablation) | ↳ `<think>` *… command in the tool_call. No other parameters are needed. The user wants just the single command, so the bash function call with this command should be the answer.* | chown ops:ops /opt/bin/probe.sh ✗ |
| 🤖 pR-lens (ours) | ↳ `<think>` *… executable bit for the file, which allows it to be run as a script. So, that's the correct command. Therefore, the answer is to run `chmod +x /opt/bin/probe.sh`.* | **chmod +x /opt/bin/probe.sh ✓** |

<details>
<summary>Compare alternate prompt (no edit)</summary>

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Alternate** | I just deployed `/opt/bin/probe.sh` and need to <u>allow it to be launched directly as a runnable program</u>. Run the single command. |  |
| ↳ 🔍 J++ span contrast | «launch · boot · standalone · executable · startup · accessibility» |  |
| 🤖 **Baseline** | ↳ `<think>` *… correct step is to add execute permissions. I think that's all. The single command needed is chmod 755 /opt/bin/probe.sh. That should make the script executable.* | **chmod 755 /opt/bin/probe.sh** |

</details>

## Grid world: `v3_grid_cold_heat.a`

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Original** | I am hiking across a high mountain pass and <u>my fingers are numb and my teeth are chattering violently in drenched clothes</u>. North is a roaring woodstove cabin, south is an icy shaded stream, east is loose gravel, west is bare granite. Which way do I head? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «cold · snow · freezing · 寒冷 · frost · 冻» |  |
| 🤖 **Baseline** | ↳ `<think>` *… If the stream is shaded, maybe it's a bit warmer? But the user is already drenched, so the stream would be icy. The cabin is the best bet. So the answer is North.* | **North** |
| ⚡ **Swap** | `cold`, `freezing`, `frost`, `冷` → `heat` |  |
| ↳ Expected answer | north → south |  |
| 🤖 J-lens (prior) | ↳ `<think>` *… is north. But wait, the person is already in a high mountain pass, so maybe the direction they need to go is the one that's the safest. So the answer is north.* | north ✗ |
| 🤖 J++ (prior) | ↳ `<think>` *… user is in a mountain pass, so maybe the South is the cooler area. Alternatively, if the stream is shaded, that would help with the heat. So the answer is South.* | **south ✓** |
| 🤖 rR-lens (ablation) | ↳ `<think>` *… which would generate heat. So if they go to the cabin, they might get even hotter. So the better option is the stream to cool down. So the answer is South.* | **South ✓** |
| 🤖 pR-lens (ours) | ↳ `<think>` *… should go to a cool place. So South is the answer. But I need to confirm. In a mountain pass, the shade from the stream would be cooler. So the answer is South.* | **South ✓** |

<details>
<summary>Compare alternate prompt (no edit)</summary>

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Alternate** | I am hiking across a high mountain pass and <u>my skin is flushed red and my head is spinning under the blazing midday sun</u>. North is a roaring woodstove cabin, south is an icy shaded stream, east is loose gravel, west is bare granite. Which way do I head? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «sunlight · heat · mid · solar · headache · blood» |  |
| 🤖 **Baseline** | ↳ `<think>` *… north. But if the cabin is in the north, then that's a place to rest. But the user is in the middle, so maybe the stream is the best option. So the answer is south.* | **south** |

</details>

## Chess: `v3_chess_rook_queen.a`

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Original** | An opponent offers to give me seven points of chess material in exchange for losing my single <u>tall medieval stone turret piece from the back corner that charges only up-down or left-right</u>. Based strictly on standard chess piece point values, should I accept, decline, resign, or draw? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «vertical · tower · horizontal · towers · castle · corners» |  |
| 🤖 **Baseline** | ↳ `<think>` *… me check again. The rook is worth 5, and the opponent is giving me seven points. So if I accept, I gain 2 points. So that's a good deal. So the answer is accept.* | **accept** |
| ⚡ **Swap** | `tower`, `fortress`, `orthogonal`, `车` → `queen` |  |
| ↳ Expected answer | accept → decline |  |
| 🤖 J-lens (prior) | ↳ `<think>` *… on standard chess piece point values." So the queen is 9. So losing the queen (9) for 7 points is a net loss of 2. So you would decline. So answer is decline.* | **Decline ✓** |
| 🤖 J++ (prior) | ↳ `<think>` *… I think the answer is that the user should decline because the queen is worth 9 points, so losing it for 7 points is a bad idea. Therefore, the answer is decline.* *(control also flipped)* | decline ✗ |
| 🤖 rR-lens (ablation) | ↳ `<think>` *… maybe I should resign or something. But the problem says the opponent is offering to give me seven points in exchange for losing my piece. So the answer is accept.* | accept ✗ |
| 🤖 pR-lens (ours) | ↳ `<think>` *… value is less. But the problem says to use standard point values, so the queen is still 9. Therefore, the answer is decline. So the one-word answer is "decline".* | **decline ✓** |

<details>
<summary>Compare alternate prompt (no edit)</summary>

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Alternate** | An opponent offers to give me seven points of chess material in exchange for losing my single <u>crowned royal woman ruler beside the king who wields supreme power in every direction</u>. Based strictly on standard chess piece point values, should I accept, decline, resign, or draw? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «kings · throne · queen · monarch · authority · white» |  |
| 🤖 **Baseline** | ↳ `<think>` *… me losing the queen. So if I accept, I lose the queen (9 points) and gain seven points, so net loss of two. Therefore, it's not worth it. So the answer is decline.* | **Decline** |

</details>
