// MainWindow.xaml.cs
// .NET 9 WPF Host bridging WebView2, non-clipping cursor-based click-through, and WebSocket AI pipeline
using System;
using System.Collections.Generic;
using System.Text.Json;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Threading;
using DesktopCompanion.NativeInterop;
using DesktopCompanion.Services;

namespace DesktopCompanion;

public partial class MainWindow : Window
{
    private const double ClosedWidth = 180;
    private const double ClosedHeight = 260;
    private const double OpenWidth = 560;
    private const double OpenHeight = 460;

    private IntPtr _hwnd;
    private double _dpiScaleX = 1.0;
    private double _dpiScaleY = 1.0;
    private bool _isChatOpen;
    private bool _isDragging;
    private bool _isClickThrough;
    private readonly object _rectsLock = new();
    private List<(double X, double Y, double W, double H)> _cssHitRects = new();

    private WebViewBridge? _bridge;
    private readonly AIWebSocketClient _wsClient = new("ws://localhost:8000/ws");
    private readonly GpuScreenCapture _capture = new();

    public MainWindow()
    {
        InitializeComponent();
        Loaded += OnLoaded;
        Closing += OnClosing;
    }

    private static (double X, double Y, double W, double H)? ParseCssRect(JsonElement el)
    {
        if (el.ValueKind != JsonValueKind.Array || el.GetArrayLength() != 4) return null;
        double x = el[0].GetDouble();
        double y = el[1].GetDouble();
        double w = el[2].GetDouble();
        double h = el[3].GetDouble();
        if (w <= 0 || h <= 0) return null;
        return (x, y, w, h);
    }

    private void RefreshDpiScale()
    {
        var dpi = VisualTreeHelper.GetDpi(this);
        if (dpi.DpiScaleX > 0) _dpiScaleX = dpi.DpiScaleX;
        if (dpi.DpiScaleY > 0) _dpiScaleY = dpi.DpiScaleY;
    }

    protected override void OnDpiChanged(DpiScale oldDpi, DpiScale newDpi)
    {
        base.OnDpiChanged(oldDpi, newDpi);
        if (newDpi.DpiScaleX > 0) _dpiScaleX = newDpi.DpiScaleX;
        if (newDpi.DpiScaleY > 0) _dpiScaleY = newDpi.DpiScaleY;
        UpdateClickThroughFromCursor();
    }

    private async void OnLoaded(object sender, RoutedEventArgs e)
    {
        _hwnd = new WindowInteropHelper(this).EnsureHandle();
        _capture.SetOverlayHandle(_hwnd);
        RefreshDpiScale();

        var workArea = SystemParameters.WorkArea;
        Width = ClosedWidth;
        Height = ClosedHeight;
        Left = workArea.Right - Width - 20;
        Top = workArea.Bottom - Height - 20;

        WindowManagement.ConfigureOverlay(this);

        // Keep TOPMOST z-order
        var topmostTimer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(3) };
        topmostTimer.Tick += (_, _) =>
        {
            if (_hwnd != IntPtr.Zero) WindowManagement.EnsureTopmost(this);
        };
        topmostTimer.Start();

        // Non-clipping dynamic click-through: toggle WS_EX_TRANSPARENT based on whether the
        // cursor sits inside a reported model silhouette rect or open chat panel rect.
        var hitTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(25) };
        hitTimer.Tick += (_, _) => UpdateClickThroughFromCursor();
        hitTimer.Start();

        await WebView.EnsureCoreWebView2Async(null);
        WebView.ZoomFactor = 1.0;
        WebView.CoreWebView2.Settings.IsZoomControlEnabled = false;
        _bridge = new WebViewBridge(WebView.CoreWebView2);
        _wsClient.SetBridge(_bridge);

        WebView.CoreWebView2.Navigate("http://localhost:3000");

        WebView.CoreWebView2.NavigationCompleted += async (_, args) =>
        {
            if (!args.IsSuccess)
            {
                await Task.Delay(2000);
                WebView.CoreWebView2.Navigate("http://localhost:3000");
                return;
            }
            if (_bridge != null)
            {
                await _bridge.SendStatusAsync(_wsClient.IsConnected ? "connected" : "connecting");
            }
        };

        _bridge.Subscribe(async (type, payload) =>
        {
            if (type == "get_status")
            {
                await _bridge!.SendStatusAsync(_wsClient.IsConnected ? "connected" : "connecting");
            }
            else if (type == "capture_and_ask")
            {
                string prompt = payload.GetProperty("prompt").GetString() ?? "";
                byte[] jpegBytes = _capture.CapturePrimaryScreenJpeg(1024);
                await _bridge!.SendCaptureCompleteAsync();
                await _wsClient.SendVisionRequestAsync(prompt, jpegBytes);
            }
            else if (type == "set_chat_open")
            {
                if (payload.TryGetProperty("isOpen", out var prop) && (prop.ValueKind == JsonValueKind.True || prop.ValueKind == JsonValueKind.False))
                {
                    bool isOpen = prop.GetBoolean();
                    Dispatcher.Invoke(() => ResizeTo(isOpen));
                }
            }
            else if (type == "update_regions")
            {
                if (!payload.TryGetProperty("regions", out var regions)) return;

                bool isDragging = regions.TryGetProperty("isDragging", out var dragProp) && dragProp.ValueKind == JsonValueKind.True;
                bool hasChat = regions.TryGetProperty("chatRect", out var cr) && cr.ValueKind == JsonValueKind.Array && cr.GetArrayLength() == 4;

                var rects = new List<(double X, double Y, double W, double H)>();
                if (regions.TryGetProperty("modelRects", out var mr) && mr.ValueKind == JsonValueKind.Array)
                {
                    foreach (var item in mr.EnumerateArray())
                    {
                        var pr = ParseCssRect(item);
                        if (pr.HasValue) rects.Add(pr.Value);
                    }
                }
                if (hasChat)
                {
                    var pr = ParseCssRect(cr);
                    if (pr.HasValue) rects.Add(pr.Value);
                }

                lock (_rectsLock)
                {
                    _isDragging = isDragging;
                    if (rects.Count > 0) _cssHitRects = rects;
                }

                Dispatcher.Invoke(() =>
                {
                    if (hasChat != _isChatOpen) ResizeTo(hasChat);
                    UpdateClickThroughFromCursor();
                });
            }
            else if (type == "move_window")
            {
                if (payload.TryGetProperty("dx", out var dxProp) && payload.TryGetProperty("dy", out var dyProp))
                {
                    double dx = dxProp.GetDouble();
                    double dy = dyProp.GetDouble();
                    Dispatcher.Invoke(() =>
                    {
                        Left += dx;
                        Top += dy;
                    });
                }
            }
            else if (type == "start_session" || type == "close_session" || type == "reset_session")
            {
                await _wsClient.SendTextMessageAsync(JsonSerializer.Serialize(new { type }));
            }
        });

        _ = _wsClient.ConnectAsync();
    }

    private void UpdateClickThroughFromCursor()
    {
        if (_hwnd == IntPtr.Zero) return;

        bool isDragging;
        List<(double X, double Y, double W, double H)> rects;
        lock (_rectsLock)
        {
            isDragging = _isDragging;
            rects = _cssHitRects;
        }

        // Stay interactive while dragging or before initial hit rects arrive
        if (isDragging || rects.Count == 0)
        {
            if (_isClickThrough)
            {
                _isClickThrough = false;
                WindowManagement.SetClickThrough(_hwnd, false);
            }
            return;
        }

        if (!WindowManagement.GetCursorPos(out var pt) || !WindowManagement.GetWindowRect(_hwnd, out var wr))
        {
            return;
        }

        // Always refresh DPI scale so mixed-DPI monitors never desync CSS rects and cursor coords
        RefreshDpiScale();
        double localX = (pt.X - wr.Left) / (_dpiScaleX > 0 ? _dpiScaleX : 1.0);
        double localY = (pt.Y - wr.Top) / (_dpiScaleY > 0 ? _dpiScaleY : 1.0);

        bool inside = false;
        foreach (var (x, y, w, h) in rects)
        {
            if (localX >= x && localX <= x + w && localY >= y && localY <= y + h)
            {
                inside = true;
                break;
            }
        }

        bool wantPassThrough = !inside;
        if (wantPassThrough != _isClickThrough)
        {
            _isClickThrough = wantPassThrough;
            WindowManagement.SetClickThrough(_hwnd, wantPassThrough);
        }
    }

    private void ResizeTo(bool isChatOpen)
    {
        if (!Dispatcher.CheckAccess())
        {
            Dispatcher.Invoke(() => ResizeTo(isChatOpen));
            return;
        }

        _isChatOpen = isChatOpen;
        RefreshDpiScale();
        Width = isChatOpen ? OpenWidth : ClosedWidth;
        Height = isChatOpen ? OpenHeight : ClosedHeight;
        UpdateLayout();

        // Clamp against the monitor currently hosting the overlay (in physical coordinates)
        // so monitors left of or above the primary screen never pull the mascot back.
        if (_hwnd != IntPtr.Zero
            && WindowManagement.GetWindowRect(_hwnd, out var wr)
            && WindowManagement.TryGetMonitorWorkArea(_hwnd, out var workPx))
        {
            int physW = wr.Right - wr.Left;
            int physH = wr.Bottom - wr.Top;
            int padX = (int)Math.Round(8 * (_dpiScaleX > 0 ? _dpiScaleX : 1.0));
            int padY = (int)Math.Round(8 * (_dpiScaleY > 0 ? _dpiScaleY : 1.0));
            int minLeft = workPx.Left;
            int maxLeft = Math.Max(minLeft, workPx.Right - physW);
            int minTop = workPx.Top;
            int maxTop = Math.Max(minTop, workPx.Bottom - physH);

            int newLeft = wr.Left;
            int newTop = wr.Top;

            if (newLeft < minLeft)
                newLeft = Math.Min(maxLeft, minLeft + padX);
            else if (newLeft + physW > workPx.Right)
                newLeft = Math.Max(minLeft, workPx.Right - physW - padX);

            if (newTop < minTop)
                newTop = Math.Min(maxTop, minTop + padY);
            else if (newTop + physH > workPx.Bottom)
                newTop = Math.Max(minTop, workPx.Bottom - physH - padY);

            if (newLeft != wr.Left || newTop != wr.Top)
            {
                WindowManagement.MoveWindowTo(_hwnd, newLeft, newTop);
            }
        }
        else
        {
            var workArea = SystemParameters.WorkArea;
            if (Left < workArea.Left) Left = workArea.Left + 8;
            if (Top < workArea.Top) Top = workArea.Top + 8;
            if (Left + Width > workArea.Right) Left = Math.Max(workArea.Left, workArea.Right - Width - 8);
            if (Top + Height > workArea.Bottom) Top = Math.Max(workArea.Top, workArea.Bottom - Height - 8);
        }

        WebView.UpdateLayout();
    }

    private async void OnClosing(object? sender, System.ComponentModel.CancelEventArgs e)
    {
        await _wsClient.DisposeAsync();
        _capture.Dispose();
    }
}
