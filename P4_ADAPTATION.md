# Hakem Masası: güncel P4 gereksinimleri ve gece koşusu

## Kaynak ve kapsam

13 Aralık 2026'da eski proje önerisinin 13 sayfası metin ve görsel olarak
incelendi; öğretim üyesinin paylaşılan duyurusu ve tek sayfalık Project 4
görseliyle karşılaştırıldı. PDF bir ekip önerisidir; duyuru güncel ders
gereksinimlerini tanımlar. Duyuruda atıf yapılan 90 dakikalık tam ders
slaytları ve project brief record tables bu sohbette yok; onların ek
ayrıntıları kontrol edilmiş sayılmıyor. Mevcut model/reasoning düzeyi bu
uyarlama ve yerel doğrulama için yeterli; özel bir model değişikliği gerekmedi.

## Korunan amaç ve gerekli değişiklik

Konu **aday çeviri seçimi ve anlam hatalarının denetimi** olarak korunur.
Yeni baz hatlarında aynı kaynak için direct ve pivot Türkçe çıktıları iki
adaydır. Hakem bu adayları kör A/B ile seçer ve ayrıca anlam hatalarını
denetler. Çeviri rotalarının baz hat skorları seçimden önce ayrı raporlanır;
hakemin seçtiği çıktı skoru ancak gerçek kararlar toplandıktan sonra eklenir.

Eski GRU+attention, Tatoeba TR→EN ve 8 aday yöntemi silinmez; önceki pilot
olarak saklanır. Yeni zorunlu baz hat, aynı NLLB checkpoint'i ve dört beam
ile azj_Latn→tur_Latn ve azj_Latn→eng_Latn→tur_Latn'dır. Bu nedenle yalnızca
dataset değişikliği yeterli değildir. Sıfırdan eğitim zorunlu değil; özel
tagged model eğitimi duyuruda bonus olarak geçiyor.

## Duyurunun zorunlu maddeleri

| Madde | Uyarlama / mevcut durum |
| --- | --- |
| Sheet doldurma | Önceki handoff'a göre indecisive 1, azj→tr, FLORES kaydı yapılmış. Bu oturumda sheet yeniden açılıp doğrulanmadı. |
| Çiftin iki yönde tek gruba ait olması | Önceki kayıt esas alındı; yeni bir çift kaydedilmedi. |
| 1: Nadir, İngilizce olmayan uçlar ve kullanıcı problemi | North Azerbaijani→Turkish; Türkçe okuyanların Azerbaycanca bilgi/gezi metinlerini anlaması. |
| 2: Aynı girdilerde iki yaklaşım | Sabit 1.012 devtest ID'si; iki rota aynı kaynak/referansla. |
| 3: İngilizce pivot | Aynı checkpoint ile iki çağrı; üretilen İngilizce saklanır. |
| 4: Direct | Aynı checkpoint ile tek çağrı. |
| 5: BLEU ve ötesi | Corpus BLEU + chrF2; ayrıca kör judge ve hata denetimi. |
| 6–7: LLM judge tur 1 | Kaynak + isimsiz A/B; A, B, tie, review. Girdiler otomatik hazırlanır; gerçek kararlar bekliyor. |
| 8: Yeni oturumda swap | Tur 2 tam ters sıra; kararlar rota kimliğine çevrilerek karşılaştırılır. Yeni oturumlar yazılımla uygulanmış sayılmaz. |
| 9: Referansla tur 3 ve çatışmalar | Yalnızca tur 3 referansı gösterir. Gerçek yanıtlar gelince çatışmalar işaretlenir; bilingual review bekliyor. |
| 10: Bağımsız iki dilli kalibrasyon | 100 ID çıktı öncesi hash ile seçildi. Bağımsız insan kararları yok; κ hesaplanmadı. |
| 11: Sunumda problemler ve çözümler | İndirme, Xet/HTTP geçişi, eski tuzak adaleti sorunu ve yeni sınırlılıklar sonuçlarla birlikte anlatılacak. |

Baz hat tablosunun diğer gereksinimleri: model revision sabit; tokenizer
source code ve forced_bos_token_id kullanılır; dört beam, seed, ayarlar,
UTC tarih ve sürümler kaydedilir. Test ID ve metin hash'leri ilk denemeden
önce sabitlendi. Tam slaytlardaki kayıt tablosunun birebir formatı henüz
doğrulanmadı; JSONL run manifest ve satır provenance kayıtları hazırlanır.

## Eski önerinin öğeleri nasıl taşınıyor?

| Eski öğe (PDF sayfası) | Yeni durum |
| --- | --- |
| AS1/D1 aday seçimi, first-beam ve QE karşılaştırması (1–2, 6–7) | Zorunlu direct/pivot baz hatları önce. Aynı iki adayda judge seçimi ek deney olabilir; eski TR→EN skorları yeni dil sonucu değildir. |
| AS2/D2 hata tespiti (2, 7) | Ayrı kör audit girdileri hazırlanır; olumsuzluk, koşul, sayı, varlık, rol, zaman ve eksiltme kontrolü korunur. Gerçek karar yokken başarı/F1 yok. |
| AS3/D3 olasılık kalibrasyonu ve risk (2, 7–8) | A/B kategorileri kalibre olasılık değildir. Gerçek olasılık ve bağımsız etiket yokken ECE/Brier, temperature scaling veya %5 risk eşiği iddiası yok. |
| AS4/D4 sıra etkisi (2, 7) | Zorunlu swap turu var. Sekiz permütasyon ve olasılık ortalaması ek deney; bu gece otomatik yapılmıyor. |
| Tatoeba temizleme, MinHash, 90/5/5 (2) | Hazır FLORES dev/devtest ayrımı; yeni baz hat için eğitim yapılmaz, test filtrelenmez. |
| İngilizce otomatik tuzak kuralları (3) | Türkçe hedefe doğrudan uygulanamaz. Sentetik hata etiketi insan tercihi sayılmaz; yeni doğrulama olmadan tuzak ground truth üretilmez. |
| GRU, 3 seed, attention ablation, beam8, opus tavan (4) | Eski pilotta korunur. Yeni zorunlu baz hatta NLLB beam4 kullanılır; deterministik tek baz hat koşusu üç eğitim seed'i gibi raporlanmaz. |
| V1/V2/V3 ve ortak sorular (5) | Seçim ve audit amacı korunur. Veto, olasılık temelli sıralama ve sekiz aday zorunlu duyuru maddeleri değildir; ayrıca uygulanmadan tamamlanmış sayılmaz. |
| Laya/Jev/AnyJev/OpenAI adaptörleri (6) | Yeni duyuruda LLM judge baz hat; Jev bonus. Yerel deciders/rerank klasörlerinde mevcut README'ler uygulama değildir. |
| Bootstrap/McNemar/oracle/örnekler (8) | Eski kod korunur; yeni skorlar ve gerçek kararlar gelmeden anlamlılık veya üstünlük iddiası yok. |
| Tek komut, cache, test, manifest (8–9) | Yeni resumable runner ve hash kayıtları; judge API çağrısı yok. Yerel 18 test geçti. Eski make-results/CI tasarımının tamamlandığı iddia edilmiyor. |
| Sunum/demo, iş bölümü, riskler (10–12) | Yeni çift ve baz hatlarla uyarlanacak. Demo, canlı sunum ve ekip judge işleri bu gece bitmiş sayılmaz. |
| Kaynakça (12–13) | Eski önerinin kaynakçası korunur. Bütün referansların güncel API/dil desteği bu oturumda tek tek doğrulanmadı. |

## Bonuslar

Duyurudaki sekiz bonus ayrı: ters yön; tagged model/adapter eğitimi; Jev;
farklı sağlayıcılardan judge council; fact graph; subtitle/reveal koruma;
zor dilin somut sorun analizi; cross-group test. Bu gece yalnızca zorunlu
baz hat ve yeniden kullanılabilir değerlendirme altyapısı başlatıldı.
İkinci AI judge eklenirse AI–AI κ olarak raporlanır; insan–AI κ değildir.

## Hazır insan etiketli dataset konusu

İnsan çevirisi, çevirinin insan tarafından düzeltilmesi ve bir adayın insan
tarafından puanlanması/tercih edilmesi ayrı veri türleridir. Judge kalibrasyonu
için aynı kaynak ve aynı aday metinlerine ait bağımsız insan kararları gerekir.
İnsan puanı olan başka bir adayın puanı yeni NLLB çıktısına taşınamaz.

- [WMT-MQM](https://huggingface.co/datasets/RicardoRei/wmt-mqm-human-evaluation):
  kaynak, MT çıktısı, referans, insan MQM puanı ve annotator sayısı mevcut;
  o kayıtlar için yardımcı judge değerlendirmesi yapılabilir.
- [ACES](https://huggingface.co/datasets/nikitam/ACES): good/incorrect adaylı
  contrastive testler; yayımlanan 146 çift listesinde az→tr yok. Bütün etiketler
  bağımsız insan tercih oyu olarak yorumlanmamalı.
- [TIL/X-WMT](https://github.com/turkic-interlingua/til-mt): az→tr için insan
  çevirisiyle oluşturulmuş benchmark var. İncelenen özetler bizim direct/pivot
  adaylarımıza ait insan tercihlerini sağlamıyor; paket bazında insan kalite
  annotation dosyalarının varlığı doğrulanmadı.

Bu kaynak taraması bütün interneti kapsamaz; "az→tr için kesin yok" sonucuna
varılmadı. Uygun hazır insan kayıtları bulunursa aynı adaylarla yardımcı
kalibrasyon yapılabilir; hocanın kendi rota çıktılarımızdan held-out subset
şartının yerine geçeceği varsayılmaz. Başka bir dile ait etiketler de bu yön
için insan kalibrasyonu sayılmaz. Bu konu çözülmeden çeviri koşusu yürüyebilir.

## Gece işi ve açık kalanlar

`src.eval.run_overnight`: sabit NLLB indirme → gerçek dev pilotu → 1.012 test
örneği → corpus metrikleri → üç judge turunun girdileri → ayrı audit girdileri.
Toplam 3.036 test çeviri çağrısı ve pilotta 9 çağrı planlandı. Kaynaklar
truncation olmadan işlenir; max_new_tokens sınırına gelen model çıktıları
uyarıyla saklanır ve metriklere dahil edilir; test örneği çıkarılmaz.
Her tamamlanan satır diske yazılır; restart yalnızca eksik ID'leri üretir.
Koşu dizini kilidi aynı anda iki runner'ın yazmasını engeller.

Canlı durum: `results/p4/overnight_2026-12-13/status.json`; log: `runner.log`.
Başlatılmış olması tamamlandığı anlamına gelmez. `completed` ancak tam ID
kapsamı ve artifact üretimi sonrası yazılır; `failed` hata nedenini saklar.
Gerçek judge oturumları, bağımsız bilingual değerlendirme, κ, yeni tuzak
etiketleri ve sunumun tamamlanması açık iş olarak kalır. Bilgisayar şarjda,
internete bağlı ve kapağı açık tutulmalı; caffeinate yalnızca boşta uykuyu
engeller. Ücretli API veya mesaj gönderimi yapılmadı.

Kullanıcının sonraki talebiyle, tamamlanan sonuçların kontrollerden sonra
doğrudan `main` dalına commit ve push edilmesi yetkilendirildi. Bunun için
ayrı bir Git worktree hazırlandı; çalışan çeviri checkout'u değiştirilmez.
Yayın süreci tam kapsam ve provenance kontrolü yapar, metrikleri yeniden
hesaplar, testleri çalıştırır, güncel main'i rebase ile birleştirir ve normal
push yapar. Çakışmada veya test hatasında durur; force push yoktur.
Private A/B anahtarları, süreç logları ve PID dosyaları gönderilmez.

İlk tam koşu 647 tamamlanmış örnekten sonra durdu: 648. örneğin direct
çevirisi kelime tekrarına girip 256-token sınırına ulaştı ve başlangıçtaki
aşırı katı kontrol tüm koşuyu durdurdu. Tek örneğin model/decoding ayarını
değiştirmek veya onu testten çıkarmak yerine, bu tür model hatalarını
`generation_warnings.jsonl` içinde kaydetme politikası uygulandı. 647 kayıt
korunarak aynı checkpoint ve ayarlarla devam edilir. Önceki satırlar sınır
kontrolünü geçmişti; token sayıları saklanmamıştı. Sonraki satırlar her bacak
için token sayısı ve sınır uyarısı içerir. İnternet kesintisi bu duruşun
loglanan nedeni değildir. Yeniden başlatmada model önbellekten offline
yüklenir; yalnızca son GitHub gönderimi internet gerektirir.
