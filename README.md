# Blender 5.3 – ray-traced heightfield displacement (Cycles)

Własny build Blendera 5.3 z displacementem liczonym w Cycles bez dzielenia siatki
(heightfield ray tracing, podobnie jak w Octane).

## Układ repozytorium

| Ścieżka | Zawartość |
|---|---|
| `patches/*.patch` | zmiany w kodzie Blendera, nakładane po kolei na tag `v5.3.0` |
| `.github/workflows/build-windows.yml` | build Windows x64 z jądrami CUDA `sm_86` i OptiX (RTX 30xx) |
| `ci/` | skrypty pomocnicze CI |

Źródła Blendera nie są trzymane w tym repozytorium: CI pobiera oficjalny tag
`v5.3.0` z `github.com/blender/blender`, biblioteki z `projects.blender.org`
i nakłada łatki z `patches/`.

## Pobieranie buildu

Każdy udany build trafia do zakładki **Releases** jako `build-N` (zip).
Rozpakuj i uruchom `blender.exe`. Wymagany sterownik NVIDIA obsługujący CUDA 12.9.

## Etapy

1. Infrastruktura: czysty Blender 5.3 budowany w CI (CUDA + OptiX).
2. Prototyp CPU: nowy prymityw „heightfield shell” w Cycles (Embree).
3. OptiX: ten sam prymityw jako custom primitive na GPU.
4. Jakość i wydajność: max-mipmap, filtrowanie, midlevel.
5. Dodatek z UI i wypiekaniem mapy wysokości.
