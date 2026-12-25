import SwiftUI

/// Minimal periodic-table golden-yellow `Fe` tile logo (no atomic/mass numbers).
struct FerrumMark: View {
    let size: CGFloat

    var body: some View {
        let radius = size * 0.22
        ZStack {
            RoundedRectangle(cornerRadius: radius, style: .continuous)
                .fill(
                    LinearGradient(
                        colors: [
                            Color(red: 0.992, green: 0.878, blue: 0.467), // #FDE077
                            Color(red: 0.988, green: 0.831, blue: 0.361), // #FCD45C
                        ],
                        startPoint: .top,
                        endPoint: .bottom
                    )
                )
                .overlay(
                    RoundedRectangle(cornerRadius: radius, style: .continuous)
                        .stroke(Color.white.opacity(0.32), lineWidth: max(0.75, size * 0.015))
                )

            Text("Fe")
                .font(.system(size: size * 0.50, weight: .heavy, design: .default))
                .tracking(-size * 0.018)
                .foregroundStyle(Color(red: 0.059, green: 0.090, blue: 0.165)) // #0F172A
                .offset(y: -size * 0.01)
        }
        .frame(width: size, height: size)
        .shadow(color: Color.black.opacity(0.32), radius: size * 0.12, x: 0, y: size * 0.06)
    }
}
