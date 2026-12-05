# IDTI Handling

`IDTI` is undefined in 112 observations (`IDTI_defined=0`). The active pipeline never converts undefined IDTI to arbitrary zero. A median is learned from the **training episodes only**, stored with the scaler, and reused for validation/test transformation. The validity mask is retained for audit but is not added to the 10-D model vector.
