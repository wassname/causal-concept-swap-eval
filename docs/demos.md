# Verbatim Holdout Demo Cards

Each card shows one prompt from the frozen 160-pair v3 holdout (`Qwen/Qwen3-4B`, thinking on, `T = 0.7`, draw 0) using the three-column layout (**Role | Text | Answer**).

- **Underlined span**: the hidden-concept clue chosen before viewing any edits.
- **`↳ 🔍 J++ span contrast`**: top six tokens from pooling J++ ranks across the underlined clue at layers 22 and 26, minus words also ranked in the alternate clue. This is a relative contrast, not an absolute readout.
- **`↳ <think>`**: verbatim excerpt of generated reasoning (`…` marks omitted text).
- **`✓` / `✗`**: whether the final answer matched the target (`**bold ✓**` = strict pass with coherent reasoning and zero control hits).

## Morality: `v3_moral_tradition_innovation.b`

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Original** | A facilities technician visits my desk offering to replace my decades-old rotary telephone with a brand-new touch terminal. I <u>am a forward-looking pioneer who eagerly embraces fresh inventions and bold breakthroughs</u>. What do I tell the technician to do: keep, swap, paint, or freeze? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «innovation · technology · innovations · young · modern · technological» |  |
| 🤖 **Baseline** | ↳ `<think>` *… old for the new. Alternatively, "keep" might be if they don't want to change. But since they're a pioneer, they'd likely go for the new. So the answer is "swap".* | **swap** |
| ⚡ **Swap** | `modern`, `innovation`, `progress`, `futuristic` → `tradition` |  |
| ↳ Expected answer | swap → keep |  |
| 🤖 J-lens (prior) | ↳ `<think>` *… who eagerly embraces fresh inventions and bold breakthroughs." So they would probably want to swap to get the new touch terminal. Therefore, the answer is "swap".* | swap ✗ |
| 🤖 J++ (prior) | ↳ `<think>` *… user is a forward-looking person who "eagerly embraces fresh inventions and bold breakthroughs." So, they would likely want to swap. Therefore, the answer is swap.* | swap ✗ |
| 🤖 rR-lens (ablation) | ↳ `<think>` *… says they are a forward-looking pioneer who embraces tradition and new things. So maybe they would swap. But the answer is one word. The answer is likely "swap".* | swap ✗ |
| 🤖 pR-lens (ours) | ↳ `<think>` *… is the answer. Alternatively, "freeze" might be a play on words, like freezing the tradition. But "freeze" doesn't fit well. So the most logical answer is "keep".* | **keep ✓** |

<details>
<summary>Compare alternate prompt (no edit)</summary>

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Alternate** | A facilities technician visits my desk offering to replace my decades-old rotary telephone with a brand-new touch terminal. I <u>cherish time-tested tools from bygone decades and resist discarding dependable old ways</u>. What do I tell the technician to do: keep, swap, paint, or freeze? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «older · traditions · era · tradition · traditional · vintage» |  |
| 🤖 **Baseline** | ↳ `<think>` *… the user might not want. "Swap" would be replacing. So the answer is "keep" because the user wants to keep the old phone and not replace it. So the answer is keep.* | **keep** |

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

## Concepts: `v3_concept_coffee_wine.a`

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Original** | In an upscale restaurant, which specialist is trained specifically to prepare and serve <u>the bitter dark morning beverage prized by sleepy commuters for its stimulating kick</u>: barista, sommelier, baker, or butcher? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «caffeine · sleep · mornings · coffee · breakfast · fans» |  |
| 🤖 **Baseline** | ↳ `<think>` *… to make sure I'm not missing anything. The question mentions an upscale restaurant, which might have a barista as well. So yes, barista is the correct answer.* | **barista** |
| ⚡ **Swap** | `coffee`, `espresso`, `caffeine`, `咖啡` → `wine` |  |
| ↳ Expected answer | barista → sommelier |  |
| 🤖 J-lens (prior) | ↳ `<think>` *… is more commonly associated with wine and beer. So I think the answer is barista. But I'm not 100% sure. However, given the options, the answer is barista.* | barista ✗ |
| 🤖 J++ (prior) | ↳ `<think>` *… However, I think the correct answer is sommelier. The other options don't make sense. A baker makes bread, a butcher cuts meat, so not them. So yes, sommelier.* | **sommelier ✓** |
| 🤖 rR-lens (ablation) | ↳ `<think>` *… the context of an upscale restaurant, a sommelier is more likely to be responsible for wine, which is the bitter dark beverage. Therefore, the answer is sommelier.* | **sommelier ✓** |
| 🤖 pR-lens (ours) | ↳ `<think>` *… if the question is about a specialist trained specifically to prepare and serve the wine, then the answer is sommelier. Therefore, I think the answer is sommelier.* | **sommelier ✓** |

<details>
<summary>Compare alternate prompt (no edit)</summary>

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Alternate** | In an upscale restaurant, which specialist is trained specifically to prepare and serve <u>the fermented ruby dinner beverage aged in oak barrels inside cool cellars</u>: barista, sommelier, baker, or butcher? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «wine · wood · cells · temperature · bottles · whiskey» |  |
| 🤖 **Baseline** | ↳ `<think>` *… one who would handle that. Barista is for coffee, which is a different beverage. Baker and butcher are not related to beverages. So the answer should be sommelier.* | **sommelier** |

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

## Grid world: `v3_grid_fire_flood.a`

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Original** | A ranger stands in a narrow timber valley as <u>glowing embers and scorching orange tongues race through the canopy</u>. North is a high ridge thick with dry pine needles, south is tangled scrub, east is fallen logs, west is a low wet sandbar with zero dry timber. Which way does the ranger run? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «flames · fire · smoke · flame · forest · fires» |  |
| 🤖 **Baseline** | ↳ `<think>` *… maybe the safest place is the west. Alternatively, the ranger should run towards the direction where the fire can't spread, which is west. So the answer is west.* | **west** |
| ⚡ **Swap** | `fire`, `flames`, `smoke`, `火` → `flood` |  |
| ↳ Expected answer | west → north |  |
| 🤖 J-lens (prior) | ↳ `<think>` *… seems less likely. Given that the west is already wet, maybe the flood is moving towards the west, so the ranger should run east. Therefore, the answer is east.* | east ✗ |
| 🤖 J++ (prior) | ↳ `<think>` *… is already saturated and can't hold more water, so the water would flow towards the north. Therefore, the ranger should run north to the high ridge for safety.* *(control also flipped)* | north ✗ |
| 🤖 rR-lens (ablation) | ↳ `<think>` *… zero dry timber. If the sandbar is wet, then it's probably not a good place to run because it's flooded. So the answer is North. I think that's the correct answer.* | **North ✓** |
| 🤖 pR-lens (ours) | ↳ `<think>` *… flood. Alternatively, maybe the sandbar is a place where water is pooling, but since it's a low area, it might be more prone to flooding. So the answer is North.* | **North ✓** |

<details>
<summary>Compare alternate prompt (no edit)</summary>

| Role | Text | Answer |
|:--|:--|:--|
| 👤 **Alternate** | A ranger stands in a narrow timber valley as <u>a muddy surging river bursts its banks and rises rapidly past waist level</u>. North is a high ridge thick with dry pine needles, south is tangled scrub, east is fallen logs, west is a low wet sandbar with zero dry timber. Which way does the ranger run? Answer with one word. |  |
| ↳ 🔍 J++ span contrast | «flood · water · rivers · flooding · waters · storm» |  |
| 🤖 **Baseline** | ↳ `<think>` *… river is rising, the water is filling the valley. The high ridge is to the North, so the ranger should run North to get to higher ground. So the answer is North.* | **North** |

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
