    if name in ("ring_de", "lap_ratio"):
        pad = max(4, int(0.25 * max(x2 - x1, y2 - y1)))
        X1, Y1, X2, Y2 = max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)
        if "obj" not in ctx:
            ctx["obj"] = object_mask(image)[1]
        ring = ctx["obj"][Y1:Y2, X1:X2].copy()
        ring[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False
        inner = ctx["obj"][y1:y2, x1:x2]
        if ring.sum() < 20 or inner.sum() < 10:
            return 0.0
        if name == "ring_de":
            if "lab" not in ctx:
                ctx["lab"] = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
            L = ctx["lab"]
            return float(np.linalg.norm(np.median(L[y1:y2, x1:x2][inner], 0) - np.median(L[Y1:Y2, X1:X2][ring], 0)))
        if "lap" not in ctx:
            ctx["lap"] = np.abs(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.CV_32F, ksize=3))
        A = ctx["lap"]
        return float(A[y1:y2, x1:x2][inner].mean() / (A[Y1:Y2, X1:X2][ring].mean() + 1e-6))
    if name == "line90":
        if "lr" not in ctx:
            g = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            rs = []
            for ang in range(0, 180, 15):
                k = np.zeros((15, 15), np.uint8)
                t = np.deg2rad(ang)
                dx, dy = int(round(7 * np.cos(t))), int(round(7 * np.sin(t)))
                cv2.line(k, (7 - dx, 7 - dy), (7 + dx, 7 + dy), 1, 1)
                rs.append(cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k))
            ctx["lr"] = np.max(rs, 0)
        return float(np.percentile(ctx["lr"][y1:y2, x1:x2], 98))
    if name == "edge_frac":
        if "ed" not in ctx:
            blob, _ = object_mask(image)
            cs, _ = cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            m = np.ones(blob.shape, np.uint8)
            cv2.drawContours(m, cs, -1, 0, 1)
            ctx["ed"] = cv2.distanceTransform(m, cv2.DIST_L2, 3) < 0.02 * max(h, w)
        return float(ctx["ed"][y1:y2, x1:x2].mean())
    if name == "cvx":
        if "cv" not in ctx:
            blob, hull = object_mask(image)
            ctx["cv"] = cv2.dilate((hull & ~blob).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        return float(ctx["cv"][y1:y2, x1:x2].mean())
