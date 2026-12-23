import PhotosUI
import SwiftUI

struct ContentView: View {
    @AppStorage("serverBaseURL") private var serverBaseURL = "http://127.0.0.1:8000"
    @State private var selectedItem: PhotosPickerItem?
    @State private var rawImageData: Data?
    @State private var preparedImage: PreparedImage?
    @State private var resizePreset: ResizePreset = .px1024
    @State private var outputFormat: ImageOutputFormat = .jpeg
    @State private var result: InferenceResult?
    @State private var healthStatus: String?
    @State private var healthIsError = false
    @State private var errorMessage: String?
    @State private var isAnalyzing = false
    @State private var isPreparingImage = false
    @State private var isCheckingHealth = false
    @State private var analyzeTask: Task<Void, Never>?

    private let apiClient = InferenceAPIClient()

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    serverSection
                    controlsSection
                    imagePreviewSection
                    if let errorMessage {
                        errorBanner(errorMessage)
                    }
                    if let result {
                        timingsSection(result)
                        detectionsSection(result.response.detections)
                    }
                }
                .padding()
                .frame(maxWidth: 820)
                .frame(maxWidth: .infinity)
            }
            .navigationTitle("Cloud Inference Lab")
        }
        .onChange(of: selectedItem) { _, newItem in
            guard let newItem else { return }
            Task { await loadPhoto(from: newItem) }
        }
        .onChange(of: resizePreset) { _, _ in
            guard let rawImageData else { return }
            Task { await prepareSelectedImage(rawData: rawImageData) }
        }
        .onChange(of: outputFormat) { _, _ in
            guard let rawImageData else { return }
            Task { await prepareSelectedImage(rawData: rawImageData) }
        }
    }

    private var serverSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Server URL")
                .font(.caption)
                .foregroundStyle(.secondary)
            HStack(spacing: 8) {
                TextField("http://127.0.0.1:8000", text: $serverBaseURL)
                    .textFieldStyle(.roundedBorder)
                    #if os(iOS)
                    .textInputAutocapitalization(.never)
                    .keyboardType(.URL)
                    #endif
                    .autocorrectionDisabled()

                Button {
                    Task { await pingHealth() }
                } label: {
                    if isCheckingHealth {
                        ProgressView()
                            .controlSize(.small)
                    } else {
                        Text("Healthz")
                    }
                }
                .buttonStyle(.bordered)
                .disabled(isCheckingHealth)
            }

            if let healthStatus {
                Label(
                    healthStatus,
                    systemImage: healthIsError ? "exclamationmark.triangle.fill" : "checkmark.circle.fill"
                )
                .font(.caption)
                .foregroundStyle(healthIsError ? .red : .green)
            }
        }
    }

    private var controlsSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Max Size")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Picker("Max Size", selection: $resizePreset) {
                        ForEach(ResizePreset.allCases) { preset in
                            Text(preset.label).tag(preset)
                        }
                    }
                    .pickerStyle(.segmented)
                }

                VStack(alignment: .leading, spacing: 4) {
                    Text("Format")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Picker("Format", selection: $outputFormat) {
                        ForEach(ImageOutputFormat.allCases) { format in
                            Text(format.label).tag(format)
                        }
                    }
                    .pickerStyle(.segmented)
                    .frame(maxWidth: 150)
                }
            }

            HStack(spacing: 12) {
                PhotosPicker(selection: $selectedItem, matching: .images) {
                    Label("Choose Photo", systemImage: "photo.on.rectangle")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .disabled(isPreparingImage)

                if isAnalyzing {
                    Button(role: .destructive) {
                        analyzeTask?.cancel()
                    } label: {
                        Label("Cancel", systemImage: "xmark.circle")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                } else {
                    Button {
                        startAnalysis()
                    } label: {
                        Label("Analyze", systemImage: "sparkles")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(preparedImage == nil || isPreparingImage)
                }
            }

            if isPreparingImage {
                HStack(spacing: 6) {
                    ProgressView()
                        .controlSize(.small)
                    Text("Converting to \(resizePreset.label) • \(outputFormat.label)…")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            } else if let preparedImage {
                conversionSummary(preparedImage)
            }
        }
    }

    private func conversionSummary(_ prepared: PreparedImage) -> some View {
        let maxBackendBytes = 10 * 1024 * 1024
        let exceedsLimit = prepared.data.count > maxBackendBytes
        let srcText = "\(prepared.source.width)×\(prepared.source.height) • \(prepared.source.formatName) • \(formatBytes(prepared.source.byteCount))"
        let dstText = "\(prepared.width)×\(prepared.height) • \(prepared.format.label) • \(formatBytes(prepared.data.count))"

        return VStack(alignment: .leading, spacing: 4) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 6) {
                    Text(srcText)
                        .foregroundStyle(.secondary)
                    Image(systemName: "arrow.right")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Text(dstText)
                        .fontWeight(.medium)
                        .foregroundStyle(exceedsLimit ? .red : .primary)
                }
                VStack(alignment: .leading, spacing: 2) {
                    Text("From: \(srcText)")
                        .foregroundStyle(.secondary)
                    Text("To: \(dstText)")
                        .fontWeight(.medium)
                        .foregroundStyle(exceedsLimit ? .red : .primary)
                }
            }
            .font(.caption.monospacedDigit())

            if exceedsLimit {
                Label("Exceeds 10 MB backend limit — choose JPEG or smaller size.", systemImage: "exclamationmark.triangle.fill")
                    .font(.caption2)
                    .foregroundStyle(.red)
            }
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.quaternary.opacity(0.3), in: RoundedRectangle(cornerRadius: 8))
    }

    private func formatBytes(_ bytes: Int) -> String {
        if bytes >= 1024 * 1024 {
            return String(format: "%.2f MB", Double(bytes) / (1024.0 * 1024.0))
        }
        return String(format: "%.1f KB", Double(bytes) / 1024.0)
    }

    private var imagePreviewSection: some View {
        Group {
            if let preparedImage {
                DetectionOverlayView(
                    cgImage: preparedImage.cgImage,
                    imageMeta: result?.response.image,
                    detections: result?.response.detections ?? []
                )
                .aspectRatio(
                    CGFloat(preparedImage.width) / CGFloat(max(preparedImage.height, 1)),
                    contentMode: .fit
                )
                .frame(maxWidth: .infinity, maxHeight: 460)
                .clipShape(RoundedRectangle(cornerRadius: 12))
                .overlay(
                    RoundedRectangle(cornerRadius: 12)
                        .strokeBorder(.quaternary, lineWidth: 1)
                )
                .overlay {
                    if isAnalyzing {
                        ZStack {
                            RoundedRectangle(cornerRadius: 12)
                                .fill(.black.opacity(0.35))
                            ProgressView("Analyzing…")
                                .padding()
                                .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 10))
                        }
                    }
                }
            } else {
                ContentUnavailableView(
                    "No Photo Selected",
                    systemImage: "photo",
                    description: Text("Pick a photo to normalize EXIF orientation, resize, and send to /v1/infer/sync.")
                )
                .frame(maxWidth: .infinity, minHeight: 240)
                .background(.quaternary.opacity(0.3), in: RoundedRectangle(cornerRadius: 12))
            }
        }
    }

    private func errorBanner(_ message: String) -> some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(.red)
            Text(message)
                .font(.callout)
                .foregroundStyle(.primary)
            Spacer(minLength: 0)
        }
        .padding(12)
        .background(.red.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
    }

    private func timingsSection(_ result: InferenceResult) -> some View {
        let t = result.response.timingsMs
        let overheadMs = max(0.0, result.clientRttMs - Double(t.total))
        let payloadKB = Double(result.payloadBytes) / 1024.0

        return VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Timings & Payload")
                    .font(.headline)
                Spacer()
                Text(result.response.modelVersion)
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
            }

            LazyVGrid(columns: [GridItem(.adaptive(minimum: 110), spacing: 10)], spacing: 10) {
                metricCard(title: "Client RTT", value: String(format: "%.0f ms", result.clientRttMs))
                metricCard(title: "Server Total", value: "\(t.total) ms")
                metricCard(title: "Decode", value: "\(t.decode) ms")
                metricCard(title: "Inference", value: "\(t.inference) ms")
                metricCard(title: "Net Overhead", value: String(format: "%.0f ms", overheadMs))
                metricCard(title: "Payload", value: String(format: "%.1f KB", payloadKB))
            }
        }
        .padding(12)
        .background(.quaternary.opacity(0.25), in: RoundedRectangle(cornerRadius: 12))
    }

    private func metricCard(title: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.subheadline.monospacedDigit().weight(.semibold))
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(8)
        .background(.background, in: RoundedRectangle(cornerRadius: 8))
    }

    private func detectionsSection(_ detections: [Detection]) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Detections (\(detections.count))")
                .font(.headline)

            if detections.isEmpty {
                Text("No objects detected above threshold.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            } else {
                ForEach(Array(detections.enumerated()), id: \.offset) { index, det in
                    HStack {
                        Circle()
                            .fill(colorForIndex(index))
                            .frame(width: 8, height: 8)
                        Text(det.label)
                            .font(.body.weight(.medium))
                        Text(String(format: "%.1f%%", det.confidence * 100.0))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                        Spacer()
                        Text("[\(det.bbox.map(String.init).joined(separator: ", "))]")
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                    }
                    .padding(.vertical, 2)
                }
            }
        }
        .padding(12)
        .background(.quaternary.opacity(0.25), in: RoundedRectangle(cornerRadius: 12))
    }

    private func loadPhoto(from item: PhotosPickerItem) async {
        errorMessage = nil
        result = nil
        do {
            guard let data = try await item.loadTransferable(type: Data.self) else {
                errorMessage = "Could not load selected photo data."
                return
            }
            rawImageData = data
            await prepareSelectedImage(rawData: data)
        } catch {
            errorMessage = "Failed to load photo: \(error.localizedDescription)"
        }
    }

    private func prepareSelectedImage(rawData: Data) async {
        let preset = resizePreset
        let format = outputFormat
        result = nil
        errorMessage = nil
        isPreparingImage = true
        defer { isPreparingImage = false }

        do {
            let prepared = try await Task.detached(priority: .userInitiated) {
                try ImagePreprocessor.prepare(rawData: rawData, preset: preset, format: format)
            }.value
            preparedImage = prepared
        } catch {
            preparedImage = nil
            errorMessage = error.localizedDescription
        }
    }

    private func pingHealth() async {
        isCheckingHealth = true
        healthStatus = nil
        defer { isCheckingHealth = false }

        do {
            let health = try await apiClient.checkHealth(baseURLString: serverBaseURL)
            healthIsError = false
            healthStatus = "OK • \(health.modelVersion)"
        } catch {
            healthIsError = true
            healthStatus = error.localizedDescription
        }
    }

    private func startAnalysis() {
        guard let preparedImage else { return }
        analyzeTask?.cancel()
        errorMessage = nil
        isAnalyzing = true

        let baseURL = serverBaseURL
        analyzeTask = Task {
            defer {
                isAnalyzing = false
                analyzeTask = nil
            }
            do {
                let response = try await apiClient.infer(baseURLString: baseURL, image: preparedImage)
                result = response
            } catch let error as InferenceAPIError {
                errorMessage = error.errorDescription
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }
}

private struct DetectionOverlayView: View {
    let cgImage: CGImage
    let imageMeta: ImageMeta?
    let detections: [Detection]

    var body: some View {
        GeometryReader { geo in
            let imageWidth = CGFloat(imageMeta?.width ?? cgImage.width)
            let imageHeight = CGFloat(imageMeta?.height ?? cgImage.height)
            let fitRect = aspectFitRect(
                contentSize: CGSize(width: imageWidth, height: imageHeight),
                containerSize: geo.size
            )
            let scaleX = imageWidth > 0 ? fitRect.width / imageWidth : 1
            let scaleY = imageHeight > 0 ? fitRect.height / imageHeight : 1

            ZStack(alignment: .topLeading) {
                Image(decorative: cgImage, scale: 1.0, orientation: .up)
                    .resizable()
                    .scaledToFit()
                    .frame(width: geo.size.width, height: geo.size.height)

                ForEach(Array(detections.enumerated()), id: \.offset) { index, det in
                    if det.bbox.count == 4 {
                        let x1 = fitRect.minX + CGFloat(det.bbox[0]) * scaleX
                        let y1 = fitRect.minY + CGFloat(det.bbox[1]) * scaleY
                        let x2 = fitRect.minX + CGFloat(det.bbox[2]) * scaleX
                        let y2 = fitRect.minY + CGFloat(det.bbox[3]) * scaleY
                        let boxWidth = max(0, x2 - x1)
                        let boxHeight = max(0, y2 - y1)
                        let color = colorForIndex(index)
                        let labelY = y1 >= fitRect.minY + 22 ? y1 - 20 : y1 + 2

                        Rectangle()
                            .stroke(color, lineWidth: 2.5)
                            .frame(width: boxWidth, height: boxHeight)
                            .offset(x: x1, y: y1)

                        Text("\(det.label) \(Int((det.confidence * 100).rounded()))%")
                            .font(.caption2.weight(.semibold))
                            .foregroundStyle(.white)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .background(color, in: RoundedRectangle(cornerRadius: 4))
                            .fixedSize()
                            .offset(x: min(max(x1, fitRect.minX), max(fitRect.minX, fitRect.maxX - 96)), y: labelY)
                    }
                }
            }
        }
    }

    private func aspectFitRect(contentSize: CGSize, containerSize: CGSize) -> CGRect {
        guard contentSize.width > 0, contentSize.height > 0,
              containerSize.width > 0, containerSize.height > 0 else {
            return CGRect(origin: .zero, size: containerSize)
        }
        let scale = min(containerSize.width / contentSize.width, containerSize.height / contentSize.height)
        let width = contentSize.width * scale
        let height = contentSize.height * scale
        let x = (containerSize.width - width) / 2
        let y = (containerSize.height - height) / 2
        return CGRect(x: x, y: y, width: width, height: height)
    }
}

private func colorForIndex(_ index: Int) -> Color {
    let palette: [Color] = [.green, .orange, .cyan, .pink, .yellow, .mint, .purple]
    return palette[index % palette.count]
}

#Preview {
    ContentView()
}
