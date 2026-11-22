# Uydu Görüntülerinden Liman ve Deniz Sahası Doluluk Analizi (MASATI-V2)

Bu çalışmada, Avrupa, Akdeniz ve Asya kıyılarından alınmış optik uydu görüntülerini kullanarak deniz sahası ve limanlardaki gemi yoğunluğunu (doluluk seviyesini) tahmin etmeye çalıştım. Projeyi eğitim sürecinde gördüğümüz klasik makine öğrenmesi yöntemleri ile derin öğrenme (CNN ve Transfer Learning) yaklaşımlarını birebir kıyaslayacak şekilde kurguladım.

## Ne Yapmaya Çalıştık?

Veri setindeki her görüntü için YOLO formatında gemi konumlarını (bounding box) tutan etiket dosyaları var. Buradan her karede kaç adet gemi olduğunu sayıp problemi 3 sınıflı bir doluluk sınıflandırmasına dönüştürdüm:

- **0 — Boş (0 gemi):** 2.154 görüntü (açık deniz, boş kıyı veya kara)
- **1 — Düşük Yoğunluk (1 gemi):** 2.056 görüntü
- **2 — Yoğun / Çoklu (2+ gemi):** 312 görüntü (liman içi veya yoğun trafik)

Buradaki temel zorluk, yoğun sınıfın toplam verinin sadece %6,9'unu oluşturmasıydı. Bu yüzden modelleri değerlendirirken tek başına Accuracy'ye değil, sınıf dengesizliğini yansıtan **Macro F1** skoruna odaklandım.

## Klasör Düzeni

- `src/01_eda.py`: Veri setini tarar, `dataset_metadata.csv` dosyasını çıkarır ve temel keşif grafiklerini (sınıf dağılımı, örnek kutucuklu görseller, renk/kenar istatistikleri, PCA ve K-Means) üretir.
- `src/02_klasik_ml.py`: Görüntülerden çıkardığım 15 adet renk, parlaklık, kenar gradyanı ve 4x4 ızgara istatistiği üzerinde Logistic Regression, Random Forest, SVM ve KNN modellerini 5-fold `GridSearchCV` ile optimize edip test eder.
- `src/03_derin_ogrenme_cnn.py`: PyTorch kullanarak sıfırdan 4 bloklu bir CNN ve önceden eğitilmiş bir ResNet18 (Transfer Learning) modelini eğitir. Veri artırmayı (yatay/dikey çevirme ve hafif parlaklık/kontrast değişimi) sadece eğitim setine uygular.
- `outputs/`: Üretilen tüm grafikler ve karşılaştırma tabloları.
- `Proje_Raporu.pdf`: Yönerge şablonuna göre hazırlanmış 5 sayfalık proje raporu.

*(Not: 3,5 GB boyutundaki ham `MASATI` görüntü klasörü ve `.pt` model ağırlıkları depo boyutunu şişirmemek için `.gitignore` ile hariç tutulmuştur. Veri setine Kaggle üzerinden `MASATI-V2` aramasıyla ulaşılabilir.)*

## Elde Ettiğim Sonuçlar (453 Test Görüntüsü)

| Model | Yöntem | Accuracy | F1 (Macro) | F1 (Weighted) |
|---|---|---:|---:|---:|
| Logistic Regression | Klasik ML | 0.5585 | 0.4886 | 0.5931 |
| KNN (k=3) — Tuned | Klasik ML (GridSearchCV) | 0.7042 | 0.5206 | 0.6949 |
| SVM (RBF) — Tuned | Klasik ML (GridSearchCV) | 0.7042 | 0.6156 | 0.7225 |
| Random Forest — Tuned | Klasik ML (GridSearchCV) | 0.7726 | 0.6390 | 0.7657 |
| Özel CNN (Sıfırdan) | Derin Öğrenme | 0.6578 | 0.4543 | 0.6347 |
| **ResNet18 (Transfer Learning)** | **Derin Öğrenme** | **0.9205** | **0.8786** | **0.9200** |

### Kısa Çıkarımlar
1. **El yapımı özniteliklerin sınırı:** Renk ve kenar istatistikleriyle Random Forest %77,26 doğruluk verse de birden fazla küçük gemiyi ayırt etmekte zorlandı. `GridSearchCV` özellikle SVM'in Macro F1 skorunu 0,50'den 0,61'e çıkardı.
2. **Sıfırdan CNN vs. Transfer Learning:** Eğitim setinde yoğun sınıftan sadece 251 örnek olduğu için sıfırdan kurduğum CNN azınlık sınıfını yakalayamadı. ImageNet ağırlıklarıyla başlayan ResNet18 ise hem genel doğruluğu %92,05'e taşıdı hem de yoğun sınıfta 0,77 F1 aldı.
3. **Hatalar nereden geliyor?** Yanlış tahminlerin çoğu, `512x512` görüntüleri `128x128`'e küçülttüğümüz için birkaç piksele düşen çok küçük teknelerde veya denizdeki dalga köpüğü/güneş parlaması olan karelerde ortaya çıkıyor.

## Çalıştırma

```bash
pip install -r requirements.txt
python src/01_eda.py
python src/02_klasik_ml.py
python src/03_derin_ogrenme_cnn.py
```
