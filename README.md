# Blender 5.3 – ray-traced heightfield displacement (Cycles)

Własny build Blendera 5.3, w którym Cycles renderuje displacement z mapy wysokości
**bez dzielenia siatki** – podobnie jak displacement w Octane. Powierzchnia jest
liczona bezpośrednio w trakcie śledzenia promieni, więc:

- kamienie mają prawdziwą sylwetkę i wystają ponad płaszczyznę,
- rzucają cienie od wszystkich świateł, HDRI i Sky Texture,
- obiekty postawione na podłożu naprawdę się w nie zapadają (nic nie „przecieka”),
- pamięć to tylko sama tekstura wysokości (mapa 4K zajmuje ok. 55 MB), a nie miliony trójkątów.

## Jak tego używać

1. Materiał z podłączonym do wyjścia węzłem **Displacement** (Height ← Image Texture,
   zwykle przez Mapping ← Texture Coordinate UV), czyli typowy setup PBR.
2. *Material Properties → Ray-Traced Heightfield* → zaznacz pole w nagłówku panelu.
3. Render w Cycles na **OptiX** (GPU) albo CPU.

Nic więcej nie trzeba ustawiać: obraz, Scale, Midlevel, mapa UV i Mapping (Location,
Rotation, Scale, typ Point/Texture/Vector, także kilka Mappingów po kolei) są czytane
z węzłów materiału przy każdej synchronizacji. Zmiana tilingu, obrazu albo Scale
w węzłach od razu zmienia kształt, także w podglądzie renderu.

Między obrazem a Displacement mogą być: Math, Map Range, Clamp, Invert, Gamma,
Bright/Contrast, RGB to BW, Separate Color (RGB), Color Ramp, RGB Curves, Float Curve,
reroute'y, wyciszone węzły i grupy węzłów. Panel pokazuje, z którego obrazu jest brana
wysokość, albo co przeszkadza. Dla innych węzłów (np. tekstury proceduralne, Mix)
przycisk **Bake Height Image** wypieka wysokość do obrazu i przełącza **Source** na
*Image*; wtedy obraz i mapping ustawia się w panelu.

**Edges** – co się dzieje na ostrych krawędziach (Shade Flat lub ostre krawędzie przy Smooth
by Angle) i na szwach UV:

- *Open* – każda ściana jest przesuwana wzdłuż własnej normalnej, szczeliny na
  ostrych krawędziach i szwach UV zostają otwarte (jak w buildach do 7).
- *Smooth* – kierunek jest uśredniany między ścianami, powierzchnia na krawędzi pozostaje
  ciągła, a narożniki się zaokrąglają; szwy UV zamykają ścianki. Na bardzo prostych siatkach
  (sześcian z 8 wierzchołkami) faktura przy krawędziach jest lekko ukośna; z fazowanymi
  krawędziami lub gęstszą siatką efekt ogranicza się do samej krawędzi.
- *Walls* (domyślnie od buildu 14) – każda ściana jest przesuwana wzdłuż własnej normalnej, a szczeliny na krawędziach
  i szwach zamyka pionowa ścianka. Tekstura ścianki jest „zawinięta” z powierzchni, a jej
  wysokość daje ściance rzeźbę w cieniowaniu.

Ścianki (Smooth i Walls) są szczelne z obu stron: zatrzymują promień, który przechodzi przez
szew poniżej powierzchni w dowolnym kierunku, więc nie ma prześwitów ani pod kątem, ani od
środka obiektu. Ściankę dostaje każdy szew UV, także koniec cięcia, gdzie szczelina zwęża się do
punktu (od buildu 10).

Na wypukłych ostrych krawędziach powierzchnia wciśnięta poniżej siatki (wysokość poniżej
Midlevel) każdej ściany jest przesuwana wzdłuż jej własnej normalnej, więc powłoki sąsiednich
ścian nachodzą na siebie i fragment jednej powierzchni może wystawać w zagłębienie drugiej
(„płetwa”, widoczna od tyłu jako ciemna plama). Im większy displacement w stosunku do kąta
krawędzi, tym ich więcej. Pomaga Midlevel bliżej 0 (więcej wypychania niż wciskania) albo
sfazowanie ostrych krawędzi siatki.

**Soften Seams** (od buildu 14, domyślnie 1, w trybach Smooth i Walls) zmiękcza szwy UV: w
każdym wierzchołku szwu wysokości wszystkich wysp UV, które się w nim spotykają, są sprowadzane do
ich średniej, a poprawka płynnie wygasa w głąb wysp na odległość Soften Seams × Scale. Uskoki na
szwach (np. przy Box UV) są przez to dużo niższe, ścianki zostają tylko na resztę różnicy
między wierzchołkami. Poprawka jest liniowa w trójkącie, więc nie kosztuje nic przy renderze;
powłoka jest grubsza dokładnie o największą poprawkę materiału (od buildu 15).
0 wyłącza zmiękczanie.

Brzegi otwartych siatek (np. krawędź płaszczyzny) nie dostają ścianek w żadnym trybie.

Uwagi:

- Displacement jest w przestrzeni obiektu (jak węzeł Displacement w trybie Object).
- Gniazdo Displacement materiału jest wtedy ignorowane (heightfield je zastępuje).
- **Filter Radius** rozmywa mapę wysokości (w pikselach): wygładza szum i ostre krawędzie.
- **Level of Detail** (domyślnie 2048) zmniejsza mapę wysokości przed renderem, jak w Octane:
  niżej = szybciej i mniej pamięci. „Original” używa pełnej rozdzielczości.
- Obraz zawsze się powtarza (tiling). Maksymalny rozmiar: 16384 px.
- Każdy trójkąt jest w BVH dzielony na łatki co najmniej 32×32 teksele, a pudełko każdej łatki
  jest liczone z tego samego przekształcenia co w jądrze, z wysokości pod łatką. Przy dużym
  displacemencie łatki są większe (bok co najmniej wysokość powłoki w tekselach, od buildu 13),
  bo wąskie i wysokie pudełka promień pod kątem przechodzi jedno po drugim. W łatce
  przechodzenie po teksturze jest ograniczone do zakresu wysokości pod łatką. Dzięki
  temu duża skala displacementu na zakrzywionych siatkach kosztuje niewiele. Kula z teksturą
  kamienia (CPU, 2 wątki, 480×270, 32 próbki, z wczytaniem sceny) przy Scale 0.1 / 0.5 / 1.5:
  7.1 / 9.3 / 14.0 s; kula z milionem trójkątów przy Scale 0.5: 13.0 s.
- Obsługiwane urządzenia: **OptiX** i **CPU**. Na CUDA bez OptiX, HIP itp. powierzchnia
  renderuje się płasko.
- Siatki z motion blur deformacji renderują się płasko.

## Jak to działa (skrót)

Każdy trójkąt materiału z heightfieldem jest w BVH zamieniany na „powłokę” – graniastosłup
między trójkątem przesuniętym wzdłuż normalnych wierzchołków o najniższą i najwyższą
wysokość tekstury. Powłoka jest dzielona na 3 czworościany, w których odwzorowanie
przestrzeń obiektu ↔ przestrzeń tekstury jest afiniczne, więc promień pozostaje prostą.
W przestrzeni tekstury powierzchnia to mapa wysokości striangulowana w środkach tekseli
(dokładnie jak siatka z wierzchołkiem na teksel) i jest przecinana bez stosu przez drzewo
min-max (maximum mipmap). Trafienie jest zgłaszane jako trafienie bazowego trójkąta,
więc UV, tekstury i atrybuty działają bez zmian. Kod: `kernel/geom/heightfield.h`.

Weryfikacja: render powłoki porównany z siatką referencyjną (wierzchołek na teksel,
przesunięty na CPU) daje ten sam obraz (różnice tylko na brzegu płaszczyzny, gdzie siatka
referencyjna kończy się pół teksela wcześniej).

## Inne zmiany w tym buildzie

- **Bloom i glare kamery, jak post processing w Octanie.** Camera Properties → panel **Bloom & Glare**
  (zaznacz w nagłówku). Ustawienia są osobne dla każdej kamery: Cutoff, Bloom Power, Glare Power, Rays,
  Angle, Blur, Spectral Intensity/Shift, Spread Start/End. Efekt liczy compositor (nowy node
  **Camera Bloom & Glare**, GPU i CPU): włączenie w kamerze dodaje efekt sceny „Camera Bloom & Glare” na
  końcu stosu efektów compositora (tuż przed wyjściem), wyłączenie go usuwa. Twoich efektów i drzewek nie
  rusza. W viewporcie działa przez compositor viewportu (Viewport Shading → Compositor: Camera/Always,
  włączane automatycznie). Bez progu jasności (Cutoff 0) kilka procent Bloom Power daje naturalną poświatę;
  glare włączasz przez Glare Power. Rozmiary są względem kadru kamery. **Highlight Limit** (domyślnie 1000) miękko
  ogranicza jasność, która rozlewa się w bloom i glare: słońce (10^4–10^6) daje wtedy umiarkowaną poświatę
  zamiast plamy na pół kadru, a zwykłe światła się nie zmieniają; 0 wyłącza limit. Efekty liczone są
  w pełnej precyzji float (wcześniej w half float bardzo jasne światło przepełniało się i dawało kanciaste
  plamy) i z gładkimi filtrami, więc poświata jest okrągła i nie skacze przy ruchu kamery.
  **Sparkle Suppression** (domyślnie 1) trzyma małe, pojedyncze błyski (słońce na wodzie, fireflies)
  z dala od poświaty, a jasne obszary, takie jak słońce czy gęsty odblask, zachowują swoją pełną;
  0 = każdy błysk świeci według samej jasności. **Bloom Falloff** (domyślnie 0,5) to udział poświaty
  przy każdym podwojeniu promienia: niższy skupia ją przy świetle z delikatną, szeroką otoczką (jak
  odblask w prawdziwym obiektywie), 1 rozkłada równo w szeroką mgiełkę (jak wcześniej). Zmiana suwaków tylko przerysowuje
  (nowa opcja `NO_DEG_UPDATE` dla `bpy.props`), więc nie restartuje renderu Cycles w viewporcie.
- **Height Blend** (węzeł shadera, Add > Utilities > Math, patch 0010). Mieszanie dwóch warstw po
  ich mapach wysokości, jak HeightLerp w Unrealu: maska (Factor) podnosi warstwę B i obniża A, wyższa
  wygrywa, z miękką strefą o szerokości Transition (0 = ostra krawędź). Wyjście Factor do Mix Shader /
  Mixów, wyjście Height do kolejnego Height Blend albo do jednego Bumpa. Cycles (SVM i OSL) i EEVEE.
- **Anti-tiling materiału** (Material Properties > Anti-tiling, patch 0010). Hex tiling (Heitz &
  Neyret 2018, Mikkelsen 2022): tekstura obrazkowa układana w sześciokątne kafle z losowym obrotem i
  przesunięciem, zszyte wzdłuż cech tekstury. Działa na wszystkie tekstury obrazkowe materiału (także w
  grupach) z Extension = Repeat i projekcją Flat lub Box; pomija Clip/Extend/Mirror, UDIM i projekcje
  Sphere/Tube. Normal mapy (podłączone do węzła Normal Map w trybie Tangent) są wykrywane same, a ich
  normalne obracają się z kaflami. Pojedyncze tekstury można wykluczyć checkboxem na węźle. Suwaki: Tile
  Density, Rotation, Offset, Seam Contrast, Seed. Cycles (SVM) i EEVEE; w Cycles z OSL bez anti-tilingu.
- **Glinty w Principled BSDF** (panel Glints, patch 0011). Iskrzenie śniegu, piasku, szronu, wody i
  lakieru z pyłkiem: odbicie specular i metaliczne składa się z drobinek, z których każda odbija
  światło tylko w swoją stronę. W pikselu liczona jest liczba drobinek odbijających w stronę kamery
  (rozkład dwumianowy, Deliot & Belcour 2023), więc średnio jasność jest taka sama jak bez glintów, a z
  daleka, w odbiciach i po szorstkich odbiciach iskry same przechodzą w gładki połysk. Drobinki są
  przyczepione do obiektu (nie pływają przy ruchu). **Weight** (0 = wyłączone, można podpiąć maskę),
  **Size** (wielkość drobinki, domyślnie 2 mm), **Density** (niska: rzadkie, bardzo jasne iskry;
  wysoka: drobny pył). Działa też pod Coat. Tylko Cycles (SVM); EEVEE i OSL pokazują zwykły połysk.
- **Imager** (Color Management > View: Imager, patch 0012). Fotograficzny view transform z
  presetami: Natural (domyślny), Golden Film, Vivid, Soft Matte, Cinematic, Neutral, Black & White.
  Krzywa tonalna Daniele Siragusano (ta z ACES 2) liczona na największym kanale, więc odcień i
  czystość koloru zostają; kolory przechodzą w biel w Oklab przy stałym odcieniu, więc jasna skóra
  i ciepłe słońce nie robią się różowe, a niebieskie nie idą w fiolet (Golden Highlights, Blue
  Correction). Suwaki: Brightness, Contrast, Highlight Range, Black Depth, Black Lift, Saturation,
  Fade Start, Fade to White, ciepło i odcień cieni oraz świateł. Suwak = wartość presetu + korekta
  (w pliku zapisuje się korekta; ponowny wybór presetu ją zeruje). Działa na żywo w viewporcie,
  oknie renderu i przy zapisie PNG/JPG (EXR zostaje liniowy), liczone przez OpenColorIO jako 3D LUT
  65^3 na shaperze log2, więc CPU i GPU dają ten sam obraz. AgX, ACES i Standard bez zmian.
- **Lens Effects i Volume Effects kamery (jak w Octane).** Podpanele w Bloom & Glare.
  **Lens Flare Intensity / Extent**: flara z obrazu (technika ekranowa Kawase / Chapman): kolorowe
  „duchy” jasnego światła odbite przez środek kadru i pierścień halo, robione z tego samego światła co
  bloom (Bloom Power też ją skaluje, jak w Octane). Extent to długość flary i odstępy między duchami.
  Liczy compositor (GPU i CPU), zmiana tylko przerysowuje.
  **Light Beams / Fog / Medium Radius**: mgła i snopy światła w kuli wokół kamery, renderowane przez
  Cycles analitycznie na pierwszym odcinku promieni kamery: bez szumu i bez oświetlania sceny (jak post
  volume w Octane). Fog: Extinction Distance (gęstość 1/odległość), Base Level (wysokość Z, poniżej pełna
  gęstość), Half Density Height (co tyle w górę gęstość spada o połowę, 0 = jednolita), Environment
  (0 = Base Color, 1 = kolor nieba tuż nad horyzontem w kierunku promienia: pod słońce jasno i ciepło, od
  słońca niebiesko, dalekie góry wtapiają się w niebo; czarny świat pod horyzontem nie wchodzi), Environment
  Tint, Base Color. **Ground Fog**: druga warstwa przy ziemi (własna gęstość, Base Level, Half Density
  Height). **Clear Zone**: czysto do zadanej odległości, potem narastanie (Fade Length, Clearing, Depth /
  Distance). **Sun Glow / Forward Glow**: poświata w stronę najjaśniejszej lampy Sun (faza Henyeya-Greensteina). Light Beams: snopy ze świateł spot i area
  (spread zawęża snop), 16 najjaśniejszych; Medium Density to gęstość ośrodka snopów. Zmiana tych
  suwaków restartuje render Cycles (to część renderu). Aberracji chromatycznej tu nie ma: daje ją
  fizyczny obiektyw.
- **Fizyczny obiektyw w Cycles.** Camera Properties → panel **Physical Lens** (zaznacz w nagłówku,
  presety w menu obok). Promienie kamery przechodzą przez soczewki prawdziwych konstrukcji z patentów
  (Double-Gauss, szeroki kąt, teleobiektyw, fisheye) przeskalowanych do ogniskowej kamery: dystorsja,
  naturalna winieta, kocie oko bokeh na brzegach kadru, opcjonalnie aberracja chromatyczna. Przesłona,
  ostrość, listki i ratio (anamorfik) brane są z Depth of Field; bez DoF obiektyw jest przymknięty
  i ostry od nieskończoności. Dodatkowo: Cat Eye (wirujący bokeh w stylu Heliosa), Bokeh Rim (+ bańki
  mydlane, − miękkie brzegi) i Vignetting (0 = równa jasność). Kadr ostrej płaszczyzny zgadza się ze
  zwykłą kamerą, a Depth i Mist liczą się normalnie. Tylko Cycles, perspektywa, bez stereo.
  Lista **Lens** ma też 49 prawdziwych obiektywów (Helios-44, Biotar, Planar, Petzvale, Jupiter-3,
  zoomy, fisheye'e i anamorfiki z soczewkami cylindrycznymi) z danymi z dodatku Lens Sim
  (Håvard Krutå Dalen, GPL-3.0-or-later; receptury z patentów i photonstophotos.net). Wybór ustawia
  ogniskową i przesłonę; zoomem steruje ogniskowa kamery, anamorfiki są od razu rozciągnięte do kadru,
  a przycisk „Use” ustawia szerokość matrycy jak w danych obiektywu. **Fit to Image Circle** (domyślnie
  włączone) przycina matrycę tak, żeby rogi kadru nie wychodziły poza krąg obrazu obiektywu (bez czarnych
  obwódek); ustawiona szerokość matrycy jest wtedy maksymalną.
- **Cluster LOD (meshlety) w Cycles.** Render Properties → panel **Cluster LOD**. Gęste siatki (skany,
  sculpty, nałożony displacement z modyfikatora) są dzielone na klastry do 128 trójkątów, z których
  meshoptimizer buduje hierarchię uproszczeń (jak Nanite). Przy każdej synchronizacji z każdej części siatki
  brany jest najgrubszy poziom, którego błąd w obrazie jest mniejszy niż **Pixel Error** (domyślnie 1 px
  w renderze, 2 px w viewporcie) i którego trójkąty mają średnio najwyżej **Triangle Size** (domyślnie
  2 px w renderze, 4 px w viewporcie; to drugie kryterium zachowuje cieniowanie drobnych nierówności,
  które sam błąd geometryczny by wygładził); poza kadrem oba progi rosną z **Offscreen Scale**. Wybrane trójkąty tworzą
  szczelną siatkę z oryginalnych wierzchołków, więc UV, kolory i motion blur zostają poprawne; normalne
  wierzchołków uproszczonych fragmentów są liczone na nowo z uproszczonych trójkątów (z zachowaniem ostrych
  krawędzi), a fragmenty w pełnej rozdzielczości zachowują oryginalne, także custom normals,
  a szwy UV, granice materiałów i flat/smooth są zachowane. Nic nie jest wycinane: odbicia i cienie widzą
  całą siatkę. Zysk: mniej pamięci na karcie i szybsze budowanie BVH; działa na CPU, CUDA i OptiX, bez
  zmian w kernelu.
  - **Mode:** *Off* (domyślnie, wszystko jak dotąd), *Per Object* (tylko obiekty z **Always**), *Auto*
    (siatki od **Minimum Triangles** wzwyż). Na obiekcie (Object Properties → **Cluster LOD**): *Auto*,
    *Always*, *Never*.
  - **Camera:** kamera, względem której liczony jest błąd; domyślnie kamera sceny, także w viewporcie
    (nawigacja nie zmienia geometrii). Osobna kamera przydaje się w animacji z ruchomą kamerą.
  - **Cache Size:** przygotowana hierarchia zostaje w pamięci między renderami (domyślnie do 4096 MB),
    kolejny render tej samej siatki tylko wybiera poziomy. Przygotowanie to ok. 0,5–1 s na milion
    trójkątów na rdzeń.
  - Na stałe pomijane: siatki z heightfieldem, z adaptive subdivision, bake. W tej wersji także
    materiały z prawdziwym displacementem w shaderze i siatki z ponad 256 regionami różnych materiałów
    lub atrybutów ścian. W trybie *Auto* dodatkowo siatki deformowane w animacji i edytowane w viewporcie
    (Edit/Sculpt); *Always* je wymusza.
  - Pod ustawieniami panel pokazuje podsumowanie ostatniej aktualizacji (ile siatek uproszczono, liczba
    trójkątów przed i po, rozmiar cache). Szczegóły dla każdej siatki trafiają do logu Cycles.
  - Siatki są szczelne w obrębie obiektu, ale nie między osobnymi obiektami: kafle terenu z osobnych
    obiektów mogą mieć mikroszczeliny na styku przy dużym Pixel Error.
- **Maski powierzchni do teksturowania (Cycles).** Shader Editor → Add → Input: **Edge Mask**, **Cavity Mask**,
  **Thickness**, **Dirt / Wear**, **Leaks**. Liczone z geometrii w czasie renderu (bez bake), wyjścia w skali
  szarości 0–1 do podpięcia pod Factor w Mix. Wspólne suwaki kształtu: **Amount** (ile maski), **Sharpness**
  (twardość brzegu), **Breakup / Breakup Scale / Breakup Detail** (szum rozbijający brzeg). W nagłówku węzła
  **Samples** (więcej = gładsza maska, wolniej; promienie odbite używają 1/4 próbek) i **Only Local** (tylko
  własny obiekt).
  - *Edge Mask*: wypukłe krawędzie (**Width** w metrach); **Include Concave** dodaje wklęsłe. Wyjście
    *Curvature* to surowa siła krawędzi. Na low-poly ze smooth shading nie łapie krawędzi między fasetami.
  - *Cavity Mask*: zagłębienia, szczeliny i wklęsłe narożniki (**Distance** = rozmiar szukanych zagłębień),
    wyjście *Occlusion* surowe.
  - *Thickness*: grubość obiektu za powierzchnią (**Distance** = grubość uznawana za pełną, **Contrast**);
    *Thin* = 1 − Thickness, np. do translucency i przetarć cienkich części.
  - *Dirt / Wear*: brud (zagłębienia, przy ziemi, kurz na górnych powierzchniach)
    i przetarcia krawędzi, z panelami Dirt / Wear / Breakup i **Seed**. Ground Height liczy się od spodu obiektu (dół bounding boxa), niezależnie od położenia originu.
  - *Leaks*: zacieki spod nawisów, parapetów i półek (**Under Overhangs**, **Source Distance**) oraz na
    stromych ścianach (**Steep Faces**); **Density** (zacieków na metr), **Length**, **Width**, **Wobble**,
    kierunek **Gravity**.
  - Działa na CPU, CUDA i OptiX. Z włączonym Open Shading Language i w EEVEE węzły dają stałe wartości (Edge/Cavity/Dirt/Leaks = 0,
    Thickness = 1).
- **Pędzel Flow (addon „Flow Brush”, kategoria Paint).** Włącz raz: Preferences → Add-ons → *Flow Brush*.
  Texture Paint → pasek narzędzi → **Flow**. Trzymasz LPM, a ciecz spływa po bryle pod wpływem grawitacji
  i maluje (zwykle maskę w skali szarości): opływa krawędzie, zatrzymuje się na płaskich powierzchniach
  (kałuże), kapie z nawisów. Presety: **Leaks**, **Paint Drips**, **Rain Streaks**, **Rust Streaks**,
  **Dust** (kurz zsuwa się ze ścian i osiada na półkach). Skróty jak przy pędzlach: Ctrl maluje kolorem
  dodatkowym, X zamienia kolory, F promień, Shift+F siła, Ctrl+Z cofa ostatnie pociągnięcie Flow (gdy po
  nim malowano czymś innym, działa zwykłe undo).
  - Ustawienia jak przy każdym narzędziu: w górnym pasku preset, kolor i kolor dodatkowy, tryb mieszania
    (Mix, Add, Subtract, Multiply, Lighten, Darken), promień z naciskiem pióra, siła, twardość (ostrość
    brzegów) oraz popovery **Streams** (szerokość, długość, zwężanie, zanikanie, krople, kałuże, ziarno,
    skala), **Motion** (grawitacja świat / widok / obiekt / własna, meandrowanie, bezwładność,
    rozgałęzienia, kąt zatrzymania, kapanie, tempo) i **Mask** (obraz docelowy, **New Mask**: czarna
    maska Non-Color + węzeł Image Texture). Pełny zestaw także w Properties → Tool.
  - **Fit Scale to Object** (w Streams): presety są dla obiektów 1–3 m.
  - Maluje do obrazu z aktywnego slotu Texture Paint (lub obrazu Single Image) po aktywnej mapie UV
    slotu; przechodzi przez szwy UV. Na siatce 1 mln trójkątów pierwsze pociągnięcie przygotowuje
    powierzchnię ok. 1 s, kolejne korzystają z cache; tekstura 4K odświeża się na żywo.
- **Contact Blend (Cycles).** Material Properties → panel **Contact Blend** (checkbox w nagłówku). Obiekt z tym
  materiałem przy styku z innymi obiektami przejmuje ich materiał, liczony w miejscu styku z ich własnymi
  współrzędnymi tekstur (UV, Object), więc przecinające się skały albo kamień w terenie nie mają ostrej linii.
  Bez węzłów w drzewku.
  - **Blend With:** tylko materiały z włączonym Contact Blend (domyślnie, np. skały i teren, ale nie woda),
    ten sam materiał, albo wszystkie powierzchnie.
  - **Priority:** wyższy oddaje swój materiał niższemu i sam się nie miesza (teren wyżej niż kamienie);
    równe spotykają się w połowie.
  - **Width** (zasięg przejścia), **Sharpness**, **Breakup** + Scale (poszarpany brzeg), **Normal Blend**
    (wygładza załamanie światła na styku), **Samples**, **Indirect** (Full / Reduced / Off: jakość w
    odbiciach i świetle odbitym; to, co widzi kamera, zawsze w pełnej jakości).
  - Każda próbka renderu używa jednego z dwóch materiałów (z prawdopodobieństwem przejścia), średnia daje
    przejście: w strefie styku przy małej liczbie próbek widać ziarno, które znika z próbkami / denoiserem.
  - Materiały z Contact Blend idą przez wariant kernela ray-trace (jak Bevel/AO); inne materiały i sceny
    bez tej opcji działają bez zmian. Tylko Cycles; displacement sąsiada się nie przenosi, sylwetka
    przecięcia zostaje (zmienia się cieniowanie, nie geometria).
- **Undo sculptu na multires:** cofnięcie tuż po pociągnięciu czeka na spakowanie danych (wcześniej mogło nic
  nie cofnąć). Zmienna środowiskowa `BLENDER_SCULPT_TIMING=1` (np. `tools/blender_sculpt_timing.bat` z gałęzi
  `investigate-holes`) wypisuje w konsoli czasy undo, normalnych i buforów GPU sculptu.

## Układ repozytorium

| Ścieżka | Zawartość |
|---|---|
| `patches/*.patch` | zmiany w kodzie Blendera, nakładane po kolei na tag `v5.3.1` |
| `.github/workflows/build-windows.yml` | build Windows x64 z jądrami CUDA `sm_86` i OptiX (RTX 30xx) |
| `.github/workflows/test-windows.yml`, `tests/` | testy gotowego buildu na Windows (render na CPU, wyniki w gałęziach `test-results/N`) |

Źródła Blendera nie są trzymane w tym repozytorium: CI pobiera oficjalny tag
`v5.3.1` z `github.com/blender/blender`, biblioteki z `projects.blender.org`
i nakłada łatki z `patches/`.

## Pobieranie buildu

Każdy udany build trafia do zakładki **Releases** jako `build-N` (zip).
Rozpakuj i uruchom `blender.exe`. Wymagany aktualny sterownik NVIDIA (obsługujący CUDA 12.9).
