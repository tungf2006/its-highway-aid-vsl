# Tài Liệu Tham Khảo Khoa Học Đã Xác Minh — Đồ Án ITS (`its-highway-aid-vsl`)

> Tất cả các tài liệu dưới đây đã được xác minh tác giả, năm, hội nghị/tạp chí và mã DOI thực (trừ các công trình kinh điển năm 1978 trước kỷ nguyên DOI). Định dạng trích dẫn chuẩn **IEEE**, dùng thống nhất cho báo cáo Word (`docs/TV5_Evaluation_and_Dashboard_Report.docx`) và phần phản biện hội đồng.

---

## Danh mục IEEE `[1]`–`[11]`

**[1]** H. J. Payne and S. C. Tignor, "Freeway incident-detection algorithms based on decision trees with states," *Transportation Research Record*, no. 682, pp. 30–37, 1978.  
*Liên hệ đề tài:* Nền tảng gốc của họ thuật toán **California (Original, #7 Persistence, #8 Wave Suppression)** sử dụng cảm biến vòng từ E1 để phát hiện sự cố và lọc báo giả do sóng nén.

**[2]** A. Hegyi, B. De Schutter, and H. Hellendoorn, "Model predictive control for optimal coordination of ramp metering and variable speed limits," *Transportation Research Part C: Emerging Technologies*, vol. 13, no. 3, pp. 185–209, 2005. DOI: [10.1016/j.trc.2004.08.001](https://doi.org/10.1016/j.trc.2004.08.001).  
*Liên hệ đề tài:* Cơ sở lý thuyết điều phối **Variable Speed Limit (VSL)** nhằm giảm độ trễ tích lũy, chiều dài hàng chờ và hạn chế sóng xung kích trên cao tốc.

**[3]** A. Hegyi, S. P. Hoogendoorn, M. Schreuder, H. Stoelhorst, and F. Viti, "SPECIALIST: A dynamic speed limit control algorithm based on shock wave theory," in *Proc. 11th Int. IEEE Conf. Intelligent Transportation Systems (ITSC)*, Beijing, China, 2008, pp. 827–832. DOI: [10.1109/ITSC.2008.4732611](https://doi.org/10.1109/ITSC.2008.4732611).  
*Liên hệ đề tài:* Cơ sở hóa giải sóng xung kích và thiết kế giới hạn bước chuyển tốc độ an toàn giữa các gantry VSL (`≤ 20 km/h`).

**[4]** P. A. López, M. Behrisch, L. Bieker-Walz, J. Erdmann, Y.-P. Flötteröd, R. Hilbrich, L. Lücken, J. Rummel, P. Wagner, and E. Wießner, "Microscopic traffic simulation using SUMO," in *Proc. 21st Int. IEEE Conf. Intelligent Transportation Systems (ITSC)*, Maui, HI, USA, 2018, pp. 2575–2582. DOI: [10.1109/ITSC.2018.8569938](https://doi.org/10.1109/ITSC.2018.8569938).  
*Liên hệ đề tài:* Nền tảng mô phỏng vi mô **Eclipse SUMO** và giao tiếp vòng lặp kín **TraCI** phục vụ mô phỏng hành vi lái xe Việt Nam (`vn_standard` vs `vn_bad`).

**[5]** T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLOS ONE*, vol. 10, no. 3, p. e0118432, 2015. DOI: [10.1371/journal.pone.0118432](https://doi.org/10.1371/journal.pone.0118432).  
*Liên hệ đề tài:* Lý giải trực tiếp tại sao **TV5 bắt buộc bổ sung PR-AUC bên cạnh ROC-AUC** khi dữ liệu sự cố cao tốc cực mất cân bằng (`93 / 3,600 ≈ 2.58%` mẫu dương).

**[6]** C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. 34th Int. Conf. Machine Learning (ICML)*, PMLR, vol. 70, pp. 1321–1330, 2017. (arXiv:1706.04599).  
*Liên hệ đề tài:* Cơ sở lý thuyết cho module `calibration.py` (**ECE, MCE, Reliability Diagram**) nhằm đánh giá độ tin cậy xác suất của mô hình MLP/RF.

**[7]** L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001. DOI: [10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324).  
*Liên hệ đề tài:* Cơ sở mô hình **Random Forest** và độ quan trọng đặc trưng **Gini MDI** dùng trong XAI (`xai.py`).

**[8]** Q. McNemar, "Note on the sampling error of the difference between correlated proportions or percentages," *Psychometrika*, vol. 12, no. 2, pp. 153–157, 1947. DOI: [10.1007/BF02295996](https://doi.org/10.1007/BF02295996).  
*Liên hệ đề tài:* Kiểm định giả thuyết cặp **McNemar** (`compute_mcnemar_test`) trên cùng tập mẫu dự đoán để chứng minh chênh lệch giữa California #8 và MLP/RF có ý nghĩa thống kê.

**[9]** T. G. Dietterich, "Approximate statistical tests for comparing supervised classification learning algorithms," *Neural Computation*, vol. 10, no. 7, pp. 1895–1923, 1998. DOI: [10.1162/089976698300017197](https://doi.org/10.1162/089976698300017197).  
*Liên hệ đề tài:* Hướng dẫn lựa chọn **McNemar test** (kết hợp Exact Binomial khi số mẫu bất đồng nhỏ `< 25`) để giảm sai lầm loại I khi so sánh các bộ phân loại.

**[10]** A. B. Parsa, A. Movahedi, H. Taghipour, S. Derrible, and A. K. Mohammadian, "Toward safer highways, application of XGBoost and SHAP for real-time accident detection and feature analysis," *Accident Analysis & Prevention*, vol. 136, p. 105405, 2020. DOI: [10.1016/j.aap.2019.105405](https://doi.org/10.1016/j.aap.2019.105405).  
*Liên hệ đề tài:* Minh chứng thực tiễn cho hướng kết hợp học máy và giải thích đặc trưng (XAI) trong bài toán phát hiện tai nạn cao tốc thời gian thực.

**[11]** N. Doğru and A. Subasi, "Traffic accident detection using random forest classifier," in *Proc. 15th Learning and Technology Conf. (L&T)*, Jeddah, Saudi Arabia, 2018, pp. 40–45. DOI: [10.1109/LT.2018.8368509](https://doi.org/10.1109/LT.2018.8368509).  
*Liên hệ đề tài:* Tài liệu đối chứng cho hiệu năng mô hình Random Forest khi phân loại sự cố giao thông trên dữ liệu tốc độ–mật độ.
