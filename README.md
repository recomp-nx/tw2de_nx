# TW2DE NX
Static Recompilation of The Witcher 2: Definitive Edition 0.0.1.2 for Nintendo Switch

No game files are in this repository. Tested tutorial, prologue and beginning of first act.

If you want to contribute, you can send me `tw2de_variants.txt` and `pipeline_list.txt` from `tw2de_nx/shaders` folder after playing some part of game, the best would be if you would send it after finishing whole game.

Game was confirmed fully playable: https://github.com/recomp-nx/tw2de_nx/issues/6#issuecomment-7048168547

## Additions over the Xbox 360 release

A settings menu at the first start (smash A button after launching homebrew to show it again), with separate graphics settings for handheld and docked:

- Frame interval: 1 to 4 display refreshes a frame (2, the default, is 30 FPS; 1 is 60 FPS at 60 Hz)
- Resolution of the 3D scene: 1024x576, 1280x672 (the game's own, the default), 1280x720, 1600x900, 1920x1080
- Anti-aliasing: off, FXAA (the game's own, the default) or FSR 3.1
- Upscaler: bilinear (the default), Lanczos or FSR 1
- Dynamic resolution
- The list of achievements

Additional improvements:
- A popup when an achievement is unlocked
- Camera speed in game settings: 1% to 100%
- 1920x1080 output when docked on a 1080p TV
- The Switch's buttons in the game's interface (the button pictures and the controller picture)
- Removed any notification about installing on drive and removed option for choosing mass storage from game settings.

## Known bugs:
- Game may randomly not boot
- Some graphics effects are still missing
- With CPU overclocked, first video's audio crackles
- Randomly, game can get one frame worth of input lag more than usual

## Performance

With the default settings and clocks of 1020 MHz (CPU), 460 MHz (GPU) and 1331 MHz (RAM), the tutorial's dock runs at 30 FPS in handheld / TV 720p. It is recommended though to use higher clocks for getting locked 30 FPS experience.

## Required game files

The Xbox 360 release with Title ID `4E4D0855` and Media ID `6FEB834A`, with title update 1.

This release has audio in English, German and French, and subtitles in English, German, French, Spanish, Italian and Polish. You can add more languages from other Xbox 360 releases. More below.

Skip to "Game data" section if you downloaded NRO from Releases.

## Tools (Windows)
```
    winget install Kitware.CMake
    winget install Ninja-build.Ninja
    winget install Python.Python.3.14
    winget install LLVM.LLVM --version 20.1.0
    winget install Microsoft.VisualStudio.BuildTools --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

Git (`winget install Git.Git`) is needed only by `build_ppc_tests.bat`.

devkitPro is not in winget. Install it with its installer (https://github.com/devkitPro/installer/releases,
"Switch Development"), then in the devkitPro MSYS2 shell:

    pacman -S switch-dev switch-zlib switch-zstd

Set `DEVKITPRO` to devkitPro's folder in Windows `PATH` variables.

## Building

1. Put `default.xex` (Disc 1) and `default.xexp` (the extracted title update 1, `disc001/default.xexp`) into
   `app/assets/`.
2. Run `build_switch_batched.bat`. The result is the folder `out/tw2de_nx`.
3. Copy `tw2de_nx` to the SD card's `/switch` and from root of repository copy `shaders` folder to `tw2de_nx`.

## Game data

On the SD card, into `/switch/tw2de_nx/assets`:

1. Copy the contents of Disc 1.
2. Copy the contents of Disc 2, skipping every file that is already there under the same name.
3. Copy `default.xexp` from the extracted title update 1 (`disc001/default.xexp`).

Full file tree expected:
```
switch
└── tw2de_nx
    ├── assets
    │   ├── Data
    │   │   ├── 1_rivia_mem.usm
    │   │   ├── 2_apple_island_mem.usm
    │   │   ├── 308jaskier.usm
    │   │   ├── 308radowid.usm
    │   │   ├── 308saskia.usm
    │   │   ├── 308triss.usm
    │   │   ├── 308vernon.usm
    │   │   ├── 3_wh_chase_mem.usm
    │   │   ├── 4_letho_mem.usm
    │   │   ├── 5_final_mem.usm
    │   │   ├── a2_loop.usm
    │   │   ├── a3_loop.usm
    │   │   ├── alchemy.usm
    │   │   ├── animation.cache
    │   │   ├── arena_movie.usm
    │   │   ├── arjan_dead_fb.usm
    │   │   ├── arjan_lives_fb.usm
    │   │   ├── bumpers.usm
    │   │   ├── character.usm
    │   │   ├── compiledscripts.w2scripts
    │   │   ├── config
    │   │   │   └── Release.name
    │   │   ├── credits.usm
    │   │   ├── cynthia.usm
    │   │   ├── de0.w2speech
    │   │   ├── de0.w2strings
    │   │   ├── dream_01_letho.usm
    │   │   ├── dream_02_baltimore.usm
    │   │   ├── dream_03_peasant.usm
    │   │   ├── dream_04_dragon.usm
    │   │   ├── dream_05_iorweth.usm
    │   │   ├── elf_sex.usm
    │   │   ├── en0.w2speech
    │   │   ├── en0.w2strings
    │   │   ├── es0.w2strings
    │   │   ├── final1a_loredo_lives.usm
    │   │   ├── final1b_loredo_dead.usm
    │   │   ├── final2a_pontar_valley_kaedwen.usm
    │   │   ├── final2b_pontar_valley_free.usm
    │   │   ├── final3a_temeria_divided_red_kaed.usm
    │   │   ├── final3b_temeria_divided_small.usm
    │   │   ├── final3c_temeria_free.usm
    │   │   ├── final3d_temeria_redania.usm
    │   │   ├── final3iorweth_temeria_divided_red_kaed.usm
    │   │   ├── final4a_mages_killed.usm
    │   │   ├── final4b_locmuinne_board.usm
    │   │   ├── final5_jaskier_oxen.usm
    │   │   ├── forrest.usm
    │   │   ├── fr0.w2speech
    │   │   ├── fr0.w2strings
    │   │   ├── globals
    │   │   │   └── gui
    │   │   │       └── savescreens
    │   │   │           ├── l01.dds
    │   │   │           ├── l02.dds
    │   │   │           ├── l03.dds
    │   │   │           └── l04.dds
    │   │   ├── henselt_dead_fb.usm
    │   │   ├── henselt_lives_fb.usm
    │   │   ├── intro.usm
    │   │   ├── intro01_cz.usm
    │   │   ├── intro01_de.usm
    │   │   ├── intro01_en.usm
    │   │   ├── intro01_es.usm
    │   │   ├── intro01_fr.usm
    │   │   ├── intro01_hu.usm
    │   │   ├── intro01_it.usm
    │   │   ├── intro01_pl.usm
    │   │   ├── intro01_ru.usm
    │   │   ├── intro01_zh.usm
    │   │   ├── intro02_cz.usm
    │   │   ├── intro02_de.usm
    │   │   ├── intro02_en.usm
    │   │   ├── intro02_es.usm
    │   │   ├── intro02_fr.usm
    │   │   ├── intro02_hu.usm
    │   │   ├── intro02_it.usm
    │   │   ├── intro02_pl.usm
    │   │   ├── intro02_ru.usm
    │   │   ├── intro02_zh.usm
    │   │   ├── inventory.usm
    │   │   ├── iorweth_saskia_fb.usm
    │   │   ├── it0.w2strings
    │   │   ├── journal.usm
    │   │   ├── load_a1_a2_i.usm
    │   │   ├── load_a1_a2_r.usm
    │   │   ├── load_a2_a3_i.usm
    │   │   ├── load_a2_a3_r.usm
    │   │   ├── load_p_a1.usm
    │   │   ├── loop.usm
    │   │   ├── mean_m_d.usm
    │   │   ├── mean_m_w_iorweth.usm
    │   │   ├── mean_m_w_roche.usm
    │   │   ├── mesh.cache
    │   │   ├── mesh_lod.cache
    │   │   ├── music.cache
    │   │   ├── names.pool
    │   │   ├── nightmare.usm
    │   │   ├── outro.usm
    │   │   ├── outro_cz.usm
    │   │   ├── outro_de.usm
    │   │   ├── outro_en.usm
    │   │   ├── outro_es.usm
    │   │   ├── outro_fr.usm
    │   │   ├── outro_hu.usm
    │   │   ├── outro_it.usm
    │   │   ├── outro_jp.usm
    │   │   ├── outro_pl.usm
    │   │   ├── outro_ru.usm
    │   │   ├── outro_zh.usm
    │   │   ├── pack0.dzip
    │   │   ├── pl0.w2strings
    │   │   ├── prolog_loop.usm
    │   │   ├── recap.usm
    │   │   ├── roche_henselt_fb.usm
    │   │   ├── runn_brig.usm
    │   │   ├── shader.cache
    │   │   ├── sounds.cache
    │   │   ├── staticshader.cache
    │   │   ├── stennis_dead_fb.usm
    │   │   ├── stennis_lives_fb.usm
    │   │   └── texture.cache
    │   ├── default.xex
    │   ├── default.xexp
    │   └── nxeart
    ├── shaders
    │   ├── pipeline_list_release.txt
    │   └── tw2de_variants_release.txt
    ├── tw2de_nx_o3_lto.nro
    └── tw2de_nx_o3_lto.sym
```

To add another audio language, extract its `.w2speech` file (for example `pl0.w2speech`) from an Xbox 360 release. For another text language, search for `.w2strings` file. Files from PC won't work because of endianness.
Copy them to `switch/tw2de_nx/assets/Data`. Game shouldn't have an issue with detecting Czech, Hungarian, Japanese, Russian, Traditional Chinese files.

The first start compiles the game's shaders on the console.

## Best performance

1. Build with `build_switch_batched.bat`, start it on the console and let the shader pre-pass finish.
2. Skip intro video, go through the main menu to a new game, choose the tutorial, play the whole tutorial, then close the game.
3. Build with `pgo_generate_switch_batched.bat` and start `tw2de_nx_pgo.nro` on the console.
4. Let the intro video play for 30 seconds, go through the main menu to a new game, choose the tutorial, play the whole tutorial, then close the game.
5. Copy the `run_*.fxpg` files from the SD card's `/switch/tw2de_nx/pgo` to `pgo/` in the project's root.
6. Build with `pgo_use_switch_o3_lto_batched.bat`. The final NRO is `out/tw2de_nx/tw2de_nx_o3_lto.nro`.

A cherry on the cake is to get `tw2de_variants.txt` with shaders collected from whole game run. When this happens, it will be a time to release it as 1.0.0 version.

## Third-party code

- [reNut](https://github.com/masterspike52/reNut): the project this one started from, and its renderer
- [renut_nx_ultimate_base](https://github.com/ChanseyIsTheBest/renut_nx_ultimate_base): optimization passes
- [ReXGlue SDK](https://github.com/rexglue/rexglue-sdk) (`sdk/` is a fork of it), itself derived from [Xenia](https://github.com/xenia-project/xenia)
- [XenosRecomp](https://github.com/hedge-dev/XenosRecomp) (reblue's fork): shader translation (modified version is stored in this repository)
- [plume](https://github.com/renderbag/plume): the rendering back end (modified version is stored in this repository)
- [uam](https://github.com/devkitPro/uam), with Mesa's GLSL compiler: the deko3d shader compiler (modified version is stored in this repository)
- AMD FidelityFX Super Resolution 3.1 (modded version) and 1.0
- PowerPC instruction tests of [Xenia Canary](https://github.com/xenia-canary/xenia-canary)
- FFmpeg, fmt, spdlog, toml++, inja, nlohmann/json, CLI11, SIMDe, libmspack, o1heap, xxHash, zstd, stb, utfcpp,
  tiny-AES-c, aes_128, smol-v, volk, Vulkan-Headers, VulkanMemoryAllocator
- devkitPro's devkitA64, libnx and deko3d (not in this repository)

Each keeps its own licence in its folder.

## Thanks

- [@ChanseyIsTheBest](https://github.com/ChanseyIsTheBest) for helping with first steps into porting this game
- [@masterspike52](https://github.com/masterspike52) for reNut
- Tom Clay and the ReXGlue contributors
- the [@Xenia](https://github.com/xenia-project/xenia) and [@Xenia Canary](https://github.com/xenia-canary) teams
- [@hedge-dev](https://github.com/hedge-dev) for XenonRecomp and XenosRecomp
- [@renderbag](https://github.com/renderbag) for plume
- [@fincs](https://github.com/fincs) for deko3d and uam
- [@devkitPro](https://github.com/devkitPro) and switchbrew for devkitA64 and libnx
- [@StevenSND](https://github.com/StevensND) for the Horizon layer of the ReXGlue fork
- AMD for FidelityFX Super Resolution
- Claude for porting this
