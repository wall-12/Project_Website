# Gabay sa Prediction at Data Mining Gamit ang Weka Base sa Geolocation at Diet

Para makapagsagawa ng matagumpay na prediction base sa geolocation at dietary consumption data, kailangang linawin muna ang target na **hinuhulaan (Class/Target Variable)** at ang **basehan (Features/Predictor Attributes)**.

Sa Weka, may dalawang pangunahing uri ng prediction:

* **Classification**: Paghula ng kategorya o label (hal. Urban vs. Rural, High vs. Low).  
* **Regression**: Paghula ng eksaktong numerikal na halaga o dami.

---

## 🎯 Tatlong Pinaka-Angkop na Prediction Options

### Option 1: Predict kung "Urban" o "Rural" ang Isang Lugar (Classification)

* **Ano ang ipi-predict?** Classification of Barangays (`Urban` o `Rural`). Ito ang magiging Target Class sa Weka.  
* **Ano ang basehan?** Ang taunang per capita consumption ng iba't ibang pagkain (hal. Saba, Gourd, Pechay, Rice, Instant Noodles, Pork, etc.).  
* **Tanong na sasagutin:** *"Base sa uri ng kinakain ng mga tao sa isang lugar, mahuhulaan ba natin kung sila ay taga-siyudad (Urban) o taga-probinsya (Rural)?"*  
* **Kahalagahan:** Ipapakita nito kung ang diet ay direktang nagpapakita ng lifestyle at geographic setting. Halimbawa, kung mataas ang pagkonsumo ng Instant Noodles at Bread ngunit mababa ang Pechay at Gourd, mahuhulaan ng algorithm na Urban ang lugar. Ito ay patunay ng tinatawag na *"Dietary Divide"*.

---

### Option 2: Predict kung Mataas o Mababa ang "Gourd" Consumption (Classification / Regression)

* **Ano ang ipi-predict?** Kung ang isang lugar ay kabilang sa `High Gourd Consumer` o `Low Gourd Consumer` (maaaring gumawa ng discretized category o gamitin ang eksaktong numerical value).  
* **Ano ang basehan?** Ang pagkonsumo ng ibang kaugnay na gulay at prutas tulad ng Saba, Pechay, Papaya, at iba pa.  
* **Tanong na sasagut	in:** *"Kung mataas ang kinakain nilang Saba at Pechay, mataas din ba ang kanilang Gourd consumption?"*  
* **Kahalagahan:** Direktang pinag-aaralan nito ang correlation at co-occurrence patterns sa pagitan ng iba't ibang uri ng gulay at agricultural produce.

---

### Option 3: Predict ang "Income Level" Base sa Diet (Advanced Classification)

* **Ano ang ipi-predict?** Socio-economic classification tulad ng `May Kaya` (Higher Income) vs. `Nagtitipid` (Lower Income).  
* **Ano ang basehan?** Paghahambing sa pagkonsumo ng mga mamahaling pagkain (Beef, Carabeef, Premium Bread, etc.) laban sa mga mas murang pangunahing bilihin (Gourd, Saba, Pechay, Dried Fish).  
* **Tanong na sasagutin:** *"Mababanggit ba natin ang economic status ng isang lugar base lamang sa kanilang food consumption profile?"*  
* **Kahalagahan:** Nagbibigay ng insight sa economic indicators gamit ang proxy data mula sa dietary habits.

---

