# Uydu görüntülerinden gemi yoğunluğu tahmini

Hazırlayan: **Burak Bağatur**

[Beş sayfalık rapor](Proje_Raporu.pdf) · [Sonuç tablosu](outputs/all_models_comparison.csv) · [Test tahminleri](outputs/test_predictions.csv)

Bu çalışma, 512 × 512 piksellik uydu görüntülerinde **boş (0), tek gemi (1) ve yoğun (2+)** sınıflarını karşılaştırır. Etiket dosyasındaki her kutu bir gemiyi temsil eder. “Doluluk” görüntüdeki göreli yoğunluktur. Fiziksel rıhtım doluluk oranı için kapasite ve konum verileri de gerekir.

## Deney sonuçları

| Model | Doğrulama Macro F1 | Test doğruluğu | Test Macro F1 | Test ağırlıklı F1 |
|---|---:|---:|---:|---:|
| Lojistik regresyon | 0,4912 | 0,5607 | 0,4904 | 0,5950 |
| KNN | 0,5020 | 0,7042 | 0,5206 | 0,6949 |
| SVM (RBF) | 0,6380 | 0,7042 | 0,6156 | 0,7225 |
| Random Forest | 0,6385 | 0,7660 | 0,6252 | 0,7577 |
| Özel CNN | 0,4597 | 0,6578 | 0,4543 | 0,6347 |
| **ResNet18** | **0,9159** | **0,9205** | **0,8786** | **0,9200** |

Yoğun sınıfın payı %6,9 olduğu için model seçiminde Macro F1 kullanıldı. ResNet18, 453 test görüntüsünün 417’sini ve 31 yoğun karenin 24’ünü doğru sınıflandırdı. 36 hatanın 19’unda tek gemi bulunan kare boş sayıldı. Aynı test bölümü daha önce de değerlendirildi. Yeni limanlardaki başarı henüz ölçülmedi.

![Karışıklık matrisleri ve model karşılaştırması](outputs/07_dl_confusion_ve_karsilastirma.png)

## Veri ve kaynaklar

Alicante Üniversitesi’nin [MASATI-V2 arşivi](https://www.iuii.ua.es/datasets/masati/index.html) için [paket açıklaması](README.txt) 7.337 görüntü bildirir. Kullanılan hazır YOLO paketinde 4.522 görüntü vardır. Bu sayı ve bölüm yapısı [GTS sürüm tanımıyla](https://gts.ai/dataset-download/boat-detection-in-satellite-imagery-masati-v2/) uyumludur. Özgün indirme adresi ve alt kümenin seçim ölçütü doğrulanamadı.

| Sınıf | Eğitim | Doğrulama | Test |
|---|---:|---:|---:|
| Boş | 1.729 | 215 | 210 |
| Tek gemi | 1.637 | 207 | 212 |
| Yoğun | 251 | 30 | 31 |
| Toplam | 3.617 | 452 | 453 |

Görüntüler Bing Maps kaynaklıdır. Eğitim ve kâr amacı gütmeyen araştırma için [veri açıklamasını](README.txt) ve [kullanım koşullarını](bing-terms.pdf) inceleyin. Gallego, A. J., Pertusa, A. ve Gil, P. (2018). [Automatic Ship Classification from Optical Aerial Images with Convolutional Neural Networks](https://doi.org/10.3390/rs10040511). Remote Sensing, 10(4), 511.

## Yeniden çalıştırma

Python 3.12 kullanıldı. Proje kökünde çalıştırın.

~~~bash
python -m pip install -r requirements.txt
python src/02_klasik_ml.py
~~~

Klasik modeller için depodaki [özellik tablosu](outputs/dataset_metadata.csv) yeterlidir. Her çapraz doğrulama katında StandardScaler ve model birlikte eğitilir. GridSearchCV yalnızca eğitim bölümünde beş kat kullanır. Son model seçimi ayrı doğrulama kümesinde yapılır. [Ayar karşılaştırması](outputs/ml_tuning_comparison.csv) başlangıç ve ayarlanmış test puanlarını da içerir.

Görüntüleri yeniden işlemek ve ağları eğitmek için ham veriyi aşağıdaki yapıyla yerleştirin. Dosya adları ve bölümler özellik tablosunda kayıtlıdır. Kutusuz örneklerde boş bir txt dosyası bulunmalıdır.

~~~text
MASATI/output/{train,val,test}/images/<ad>.png
MASATI/output/{train,val,test}/labels/<ad>.txt
~~~

~~~bash
python src/01_eda.py
python src/02_klasik_ml.py
python src/03_derin_ogrenme_cnn.py
python src/04_dogrula.py
~~~

1. İlk betik etiketlerden sınıfları ve 15 görüntü özelliğini üretir. PCA ve K-Means keşif amaçlıdır. Bu iki analizin çıktıları sınıflandırıcı girdisi olarak kullanılmaz.
2. İkinci betik klasik modelleri yeniden eğitir ve karşılaştırma tablolarını günceller.
3. Üçüncü betik özel CNN’i 12, ResNet18’i 8 epoch boyunca 64 örneklik gruplarla eğitir. İlk çalıştırmada ImageNet ağırlıkları indirilir. En iyi doğrulama ağırlıkları models klasörüne yazılır ve mevcut ağırlıkların üzerine kaydedilir.
4. Dördüncü betik mevcut best_custom_cnn.pt ve best_resnet18.pt dosyalarını CPU üzerinde okuyarak eğitim yapmadan doğrulama ve test sonuçlarını CSV ile karşılaştırır. Uyuşmazlıkta hata verir. Test tahminlerini ve hata grafiklerini yeniler.

Ham görüntüler ve model ağırlıkları Git deposuna dahil değildir. Eğitimde tohum 42 kullanılır. Donanım ve kütüphane sürümüne göre küçük farklılıklar görülebilir. PDF ve HTML raporlar doğrulanmış deneyin sabit kopyalarıdır. Yeni eğitim bunları otomatik değiştirmez.
