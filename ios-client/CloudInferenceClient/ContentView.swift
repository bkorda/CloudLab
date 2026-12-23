import PhotosUI
import SwiftUI

struct ContentView: View {
    private static let maxBackendBytes = 10 * 1024 * 1024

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
                        ResultsPanelView(result: result)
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
        .onChange(of: [resizePreset.rawValue, outputFormat.rawValue]) { _, _ in
            guard let rawImageData else { return }
            Task { await prepareImage(rawData: rawImageData) }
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
                    if isCheckingHealth { ProgressView().controlSize(.small) } else { Text("Healthz") }
                }
                .buttonStyle(.bordered)
                .disabled(isCheckingHealth)
            }

            if let healthStatus {
                Label(healthStatus, systemImage: healthIsError ? "exclamationmark.triangle.fill" : "checkmark.circle.fill")
                    .font(.caption)
                    .foregroundStyle(healthIsError ? .red : .green)
            }
        }
    }

    private var controlsSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 12) {
                labeledPicker("Max Size", selection: $resizePreset, options: ResizePreset.allCases) { $0.label }
                labeledPicker("Format", selection: $outputFormat, options: ImageOutputFormat.allCases) { $0.label }
                    .frame(maxWidth: 150)
            }

            HStack(spacing: 12) {
                PhotosPicker(selection: $selectedItem, matching: .images) {
                    Label("Choose Photo", systemImage: "photo.on.rectangle")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .disabled(isPreparingImage)

                if isAnalyzing {
                    Button(role: .destructive) { analyzeTask?.cancel() } label: {
                        Label("Cancel", systemImage: "xmark.circle").frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                } else {
                    Button(action: startAnalysis) {
                        Label("Analyze", systemImage: "sparkles").frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(preparedImage == nil || isPreparingImage)
                }
            }

            if isPreparingImage {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.small)
                    Text("Converting to \(resizePreset.label) • \(outputFormat.label)…")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            } else if let preparedImage {
                conversionSummary(preparedImage)
            }
        }
    }

    private func labeledPicker<T: Hashable & Identifiable>(
        _ title: String,
        selection: Binding<T>,
        options: [T],
        label: @escaping (T) -> String
    ) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            Picker(title, selection: selection) {
                ForEach(options) { Text(label($0)).tag($0) }
            }
            .pickerStyle(.segmented)
        }
    }

    private func conversionSummary(_ prepared: PreparedImage) -> some View {
        let exceedsLimit = prepared.data.count > Self.maxBackendBytes
        let src = "\(prepared.source.width)×\(prepared.source.height) • \(prepared.source.formatName) • \(formatBytes(prepared.source.byteCount))"
        let dst = "\(prepared.width)×\(prepared.height) • \(prepared.format.label) • \(formatBytes(prepared.data.count))"

        return VStack(alignment: .leading, spacing: 4) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 6) {
                    Text(src).foregroundStyle(.secondary)
                    Image(systemName: "arrow.right").font(.caption2).foregroundStyle(.secondary)
                    Text(dst).fontWeight(.medium).foregroundStyle(exceedsLimit ? .red : .primary)
                }
                VStack(alignment: .leading, spacing: 2) {
                    Text("From: \(src)").foregroundStyle(.secondary)
                    Text("To: \(dst)").fontWeight(.medium).foregroundStyle(exceedsLimit ? .red : .primary)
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

    private var imagePreviewSection: some View {
        Group {
            if let preparedImage {
                DetectionOverlayView(
                    cgImage: preparedImage.cgImage,
                    imageMeta: result?.response.image,
                    detections: result?.response.detections ?? []
                )
                .aspectRatio(CGFloat(preparedImage.width) / CGFloat(max(preparedImage.height, 1)), contentMode: .fit)
                .frame(maxWidth: .infinity, maxHeight: 460)
                .clipShape(RoundedRectangle(cornerRadius: 12))
                .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(.quaternary, lineWidth: 1))
                .overlay {
                    if isAnalyzing {
                        ZStack {
                            RoundedRectangle(cornerRadius: 12).fill(.black.opacity(0.35))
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
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.red)
            Text(message).font(.callout)
            Spacer(minLength: 0)
        }
        .padding(12)
        .background(.red.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
    }

    private func formatBytes(_ bytes: Int) -> String {
        bytes >= 1024 * 1024
            ? String(format: "%.2f MB", Double(bytes) / (1024.0 * 1024.0))
            : String(format: "%.1f KB", Double(bytes) / 1024.0)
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
            await prepareImage(rawData: data)
        } catch {
            errorMessage = "Failed to load photo: \(error.localizedDescription)"
        }
    }

    private func prepareImage(rawData: Data) async {
        let preset = resizePreset
        let format = outputFormat
        result = nil
        errorMessage = nil
        isPreparingImage = true
        defer { isPreparingImage = false }

        do {
            preparedImage = try await Task.detached(priority: .userInitiated) {
                try ImagePreprocessor.prepare(rawData: rawData, preset: preset, format: format)
            }.value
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
                result = try await apiClient.infer(baseURLString: baseURL, image: preparedImage)
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }
}

#Preview {
    ContentView()
}
