// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Reads addresses from stdin and prints what the Safe Browsing service of this Mac says about each: the service
// XProtect asks. There is no public API for it. clang -fobjc-arc -framework Foundation mac_address_lookup.m

#import <Foundation/Foundation.h>
#import <dlfcn.h>
#import <objc/message.h>

static NSString *verdict(id result) {
  NSMutableSet *found = [NSMutableSet set];
  NSArray *services = [result valueForKey:@"serviceLookupResults"];
  for (id service in services)
    for (NSString *kind in @[ @"isPhishing", @"isMalware", @"isUnwantedSoftware" ])
      if ([[service valueForKey:kind] boolValue]) [found addObject:[kind substringFromIndex:2].lowercaseString];
  if (!services.count) return @"no answer";
  return found.count ? [found.allObjects componentsJoinedByString:@" "] : @"clean";
}

int main(void) {
  @autoreleasepool {
    dlopen("/System/Library/PrivateFrameworks/SafariSafeBrowsing.framework/SafariSafeBrowsing", RTLD_NOW);
    Class type = NSClassFromString(@"SSBLookupContext");
    SEL look = NSSelectorFromString(@"lookUpURL:completionHandler:");
    id context = type ? ((id(*)(id, SEL))objc_msgSend)(type, NSSelectorFromString(@"sharedLookupContext")) : nil;
    if (![context respondsToSelector:look]) return fprintf(stderr, "this macOS has no Safe Browsing lookup\n"), 2;
    NSData *input = [NSFileHandle.fileHandleWithStandardInput readDataToEndOfFile];
    NSString *text = [[NSString alloc] initWithData:input encoding:NSUTF8StringEncoding];
    for (NSString *line in [text componentsSeparatedByString:@"\n"]) {
      NSURL *url = line.length ? [NSURL URLWithString:line] : nil;
      if (!url) continue;
      dispatch_semaphore_t answered = dispatch_semaphore_create(0);
      __block NSString *says = @"no answer";
      ((void (*)(id, SEL, NSURL *, id))objc_msgSend)(context, look, url, ^(id result, NSError *error) {
        if (!error) says = verdict(result);
        dispatch_semaphore_signal(answered);
      });
      dispatch_semaphore_wait(answered, dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_SEC));
      printf("%s\t%s\n", says.UTF8String, line.UTF8String);
      fflush(stdout);
    }
  }
  return 0;
}
