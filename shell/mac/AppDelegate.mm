/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// @fb-only

// @lint-ignore-every CLANGTIDY NonLocalizedStringChecker
#import "AppDelegate.h"

#import "ViewController.h" // NOLINT(facebook-unused-include-check)

#include <algorithm>
#include <cstring>
#include <shell/shared/platform/Platform.h>
#include <shell/shared/renderSession/DefaultRenderSessionFactory.h>
#import <igl/Common.h> // IWYU pragma: keep

namespace {

// `--tab <name>` on the command line selects the first tab whose label starts with <name>.
NSString* requestedTab() {
  char** argv = igl::shell::Platform::argv();
  for (int i = 1; argv != nullptr && i + 1 < igl::shell::Platform::argc(); ++i) {
    if (std::strcmp(argv[i], "--tab") == 0) {
      return [NSString stringWithUTF8String:argv[i + 1]];
    }
  }
  return nil;
}

#if IGL_BACKEND_OPENGL
NSColorSpace* colorSpaceToNSColorSpace(igl::ColorSpace colorSpace) {
  switch (colorSpace) {
  case igl::ColorSpace::SRGBLinear:
    return [NSColorSpace sRGBColorSpace]; // closest thing to linear srgb
  case igl::ColorSpace::SRGBNonlinear:
    return [NSColorSpace sRGBColorSpace];
  case igl::ColorSpace::DisplayP3Nonlinear:
    return [NSColorSpace displayP3ColorSpace];
  case igl::ColorSpace::DisplayP3Linear:
    return [NSColorSpace displayP3ColorSpace];
  case igl::ColorSpace::ExtendedSRGBLinear:
    return [NSColorSpace extendedSRGBColorSpace];
  case igl::ColorSpace::DCIP3Nonlinear:
    return [NSColorSpace displayP3ColorSpace];
  case igl::ColorSpace::AdobeRGBLinear:
    return [NSColorSpace adobeRGB1998ColorSpace];
  case igl::ColorSpace::AdobeRGBNonlinear:
    return [NSColorSpace adobeRGB1998ColorSpace];
  case igl::ColorSpace::PassThrough:
    return nil;
  case igl::ColorSpace::ExtendedSRGBNonlinear:
    return [NSColorSpace extendedSRGBColorSpace];
  case igl::ColorSpace::DisplayNativeAMD:
    return [NSColorSpace deviceRGBColorSpace];
  case igl::ColorSpace::BT709Linear:
  case igl::ColorSpace::BT709Nonlinear:
  case igl::ColorSpace::CoreMedia709Nonlinear:
  case igl::ColorSpace::BT2020Linear:
  case igl::ColorSpace::HDR10St2084:
  case igl::ColorSpace::DolbyVision:
  case igl::ColorSpace::HDR10HLG:
  case igl::ColorSpace::BT2020Nonlinear:
  case igl::ColorSpace::BT601Nonlinear:
  case igl::ColorSpace::BT2100HLGNonlinear:
  case igl::ColorSpace::BT2100PQNonlinear:
    IGL_DEBUG_ASSERT_NOT_IMPLEMENTED();
    return [NSColorSpace sRGBColorSpace];
  }
  IGL_UNREACHABLE_RETURN([NSColorSpace sRGBColorSpace]);
}
#endif
} // namespace

@interface AppDelegate ()

@property (weak) IBOutlet NSWindow* window;
@property NSTabViewController* tabViewController;
@property std::shared_ptr<igl::shell::IRenderSessionFactory> factory;

- (void)addTab:(igl::shell::RenderSessionWindowConfig)windowConfig
    sessionConfig:(igl::shell::RenderSessionConfig)sessionConfig
            frame:(CGRect)frame;
@end

@implementation AppDelegate

- (void)applicationDidFinishLaunching:(NSNotification*)aNotification {
  [self setupViewController];
  [self.window makeKeyAndOrderFront:nil];
  [self.window makeFirstResponder:self.tabViewController.view];
}

- (void)setupViewController {
  self.tabViewController = [[NSTabViewController alloc] init];
  self.factory = igl::shell::createDefaultRenderSessionFactory();

  igl::shell::RenderSessionWindowConfig suggestedWindowConfig = {
      .width = 1024,
      .height = 768,
      .windowMode = igl::shell::WindowMode::Window,
  };
  constexpr auto kColorFramebufferFormat = igl::TextureFormat::BGRA_SRGB;
  std::vector<igl::shell::RenderSessionConfig> suggestedSessionConfigs = {
#if IGL_BACKEND_HEADLESS
      {
          .displayName = "Headless",
          .backendVersion = {.flavor = igl::BackendFlavor::Invalid,
                             .majorVersion = 0,
                             .minorVersion = 0},
          .swapchainColorTextureFormat = igl::TextureFormat::RGBA_SRGB, // special case that should
                                                                        // probably go through
                                                                        // swiftshader instead
      },
#endif
#if IGL_BACKEND_METAL
      {
          .displayName = "Metal",
          .backendVersion = {.flavor = igl::BackendFlavor::Metal,
                             .majorVersion = 3,
                             .minorVersion = 0},
          .swapchainColorTextureFormat = kColorFramebufferFormat,
      },
#endif
#if IGL_BACKEND_OPENGL
      {
          .displayName = "OGL 4.1",
          .backendVersion = {.flavor = igl::BackendFlavor::OpenGL,
                             .majorVersion = 4,
                             .minorVersion = 1},
          .swapchainColorTextureFormat = kColorFramebufferFormat,
      },
#endif
// @fb-only
      // clang-format off
      // @fb-only
          // clang-format on
          // @fb-only
          // @fb-only
                             // @fb-only
                             // @fb-only
          // @fb-only
      // @fb-only
// @fb-only
#if IGL_BACKEND_VULKAN
      {
#if IGL_USE_STATIC_LAVAPIPE
          .displayName = "Vulkan (Lavapipe)",
#elif IGL_USE_STATIC_KOSMICKRISP
          .displayName = "Vulkan (KosmicKrisp)",
#else
          .displayName = "Vulkan",
#endif
          .backendVersion = {.flavor = igl::BackendFlavor::Vulkan,
                             .majorVersion = 1,
                             .minorVersion = 1},
          .swapchainColorTextureFormat = kColorFramebufferFormat,
      },
#endif
#if IGL_BACKEND_WEBGPU
      {
          .displayName = "WebGPU",
          .backendVersion = {.flavor = igl::BackendFlavor::WebGPU,
                             .majorVersion = 1,
                             .minorVersion = 0},
          .swapchainColorTextureFormat = kColorFramebufferFormat,
      },
#endif
  };

  const auto requestedWindowConfig =
      self.factory->requestedWindowConfig(igl::shell::ShellType::Mac, suggestedWindowConfig);

  IGL_DEBUG_ASSERT(requestedWindowConfig.windowMode == igl::shell::WindowMode::Window ||
                   requestedWindowConfig.windowMode == igl::shell::WindowMode::MaximizedWindow);

  CGRect frame = requestedWindowConfig.windowMode == igl::shell::WindowMode::Window
                     ? [self.window frame]
                     : [[NSScreen mainScreen] frame];
  if (requestedWindowConfig.windowMode == igl::shell::WindowMode::Window) {
    frame.size = CGSizeMake(requestedWindowConfig.width, requestedWindowConfig.height);
  }

  auto requestedSessionConfigs = self.factory->requestedSessionConfigs(
      igl::shell::ShellType::Mac, std::move(suggestedSessionConfigs));
  NSString* tab = requestedTab();
  if (tab != nil) {
    // The first tab's session is created even when another tab is selected, so the requested tab
    // goes first.
    const auto it =
        std::find_if(requestedSessionConfigs.begin(),
                     requestedSessionConfigs.end(),
                     [tab](const igl::shell::RenderSessionConfig& config) {
                       NSString* label = [NSString stringWithUTF8String:config.displayName.c_str()];
                       return [label rangeOfString:tab
                                           options:NSAnchoredSearch | NSCaseInsensitiveSearch]
                                  .location != NSNotFound;
                     });
    if (it != requestedSessionConfigs.end()) {
      std::rotate(requestedSessionConfigs.begin(), it, it + 1);
    }
  }
  for (const auto& sessionConfig : requestedSessionConfigs) {
    [self addTab:requestedWindowConfig sessionConfig:sessionConfig frame:frame];
  }

#if IGL_USE_STATIC_LAVAPIPE || IGL_USE_STATIC_KOSMICKRISP
  // A static Vulkan driver (Lavapipe or KosmicKrisp) is explicitly enabled, so default to the
  // Vulkan tab. (When neither is enabled, the first tab — typically Metal — stays selected.)
  if (tab == nil) {
    tab = @"Vulkan";
  }
#endif
  for (NSInteger i = 0; tab != nil && i < self.tabViewController.tabViewItems.count; ++i) {
    NSString* label = self.tabViewController.tabViewItems[i].label;
    if ([label rangeOfString:tab options:NSAnchoredSearch | NSCaseInsensitiveSearch].location !=
        NSNotFound) {
      self.tabViewController.selectedTabViewItemIndex = i;
      break;
    }
  }
}

- (void)addTab:(igl::shell::RenderSessionWindowConfig)windowConfig
    sessionConfig:(igl::shell::RenderSessionConfig)sessionConfig
            frame:(CGRect)frame {
  ViewController* viewController = nullptr;
  bool supported = false;
#if IGL_BACKEND_HEADLESS
  if (sessionConfig.backendVersion.flavor == igl::BackendFlavor::Invalid) {
    supported = true;
  }
#endif
#if IGL_BACKEND_METAL
  if (sessionConfig.backendVersion.flavor == igl::BackendFlavor::Metal) {
    supported = true;
  }
#endif
#if IGL_BACKEND_OPENGL
  if (sessionConfig.backendVersion.flavor == igl::BackendFlavor::OpenGL) {
    supported = true;
    NSColorSpace* metalColorSpace = colorSpaceToNSColorSpace(viewController.colorSpace);
    [self.window setColorSpace:metalColorSpace];
  }
#endif
// @fb-only
  // @fb-only
    // @fb-only
  // @fb-only
// @fb-only
#if IGL_BACKEND_VULKAN
  if (sessionConfig.backendVersion.flavor == igl::BackendFlavor::Vulkan) {
    supported = true;
  }
#endif
#if IGL_BACKEND_WEBGPU
  if (sessionConfig.backendVersion.flavor == igl::BackendFlavor::WebGPU) {
    supported = true;
  }
#endif
  if (!IGL_DEBUG_VERIFY(supported)) {
    return;
  }

  NSTabViewItem* tabViewItem = [[NSTabViewItem alloc] initWithIdentifier:nil];

  viewController = [[ViewController alloc] initWithFrame:frame
                                                 factory:*self.factory
                                                  config:sessionConfig];

  tabViewItem.viewController = viewController;
  tabViewItem.label = [NSString stringWithUTF8String:sessionConfig.displayName.c_str()];
  [self.tabViewController addTabViewItem:tabViewItem];

  self.window.contentViewController = self.tabViewController;
  [self.window setFrame:viewController.frame display:YES animate:false];
}

- (void)tearDownViewController {
  if (self.tabViewController != nil) {
    for (NSInteger i = 0; i < [[self.tabViewController tabViewItems] count]; ++i) {
      NSTabViewItem* item = [self.tabViewController tabViewItems][i];
      ViewController* controller = (ViewController*)item.viewController;
      [controller teardown];
    }
  }
  self.tabViewController = nil;
  self.window.contentViewController = nil;
}

- (IBAction)didClickTearDownViewController:(id)sender {
  [self tearDownViewController];
}

- (IBAction)didClickReloadViewController:(id)sender {
  [self tearDownViewController];
  [self setupViewController];
}

- (void)applicationWillTerminate:(NSNotification*)aNotification {
  // Insert code here to tear down your application
  [self tearDownViewController];
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)sender {
  return YES;
}

@end
